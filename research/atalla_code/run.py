"""Baseline, LoRA SFT and a small GRPO proof run on a GPU notebook.

    python run.py baseline-resident --out OUT   # the model already resident in the live session, product prompt, 1 and up to 3 attempts
    python run.py small --out OUT               # Qwen3-0.6B-Base: untrained, after LoRA SFT, after GRPO; each on the same held-out tasks

``small`` loads its own copy of a 0.6B model beside whatever is already loaded and frees it when the process ends.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import statistics
import tempfile
import time
from pathlib import Path

from atalla.session import GpuSession

from handwritten import handwritten
from reward import Bench, extract
from tasks import make_split

SIZES = {"train": 420, "val": 60, "test": 100}
SMALL = "Qwen/Qwen3-0.6B-Base"


def summary(scores: list[dict], tasks: list[dict]) -> dict:
    by_kind: dict = {}
    for task, score in zip(tasks, scores):
        by_kind.setdefault(task["kind"], []).append(score["parts"]["correct"])
    return {"tasks": len(scores), "correct": sum(s["parts"]["correct"] for s in scores),
            "correct_and_printed": sum(bool(s.get("shown")) for s in scores), "executable": sum(s["parts"]["api"] for s in scores),
            "rejected": sum(s["rejected"] is not None for s in scores), "mean_reward": round(statistics.mean(s["reward"] for s in scores), 4),
            "correct_by_kind": {k: f"{int(sum(v))}/{len(v)}" for k, v in sorted(by_kind.items())}}


def few_shot(bench: Bench, examples: list[dict]) -> str:
    """Worked examples from the training domains, one per kind of operation."""
    chosen = {}
    for task in examples:
        chosen.setdefault(task["kind"], task)
    return ("\nAggregate has no filter argument: filter, deduplicate or join first and pass the returned .id. Print the final .rows.\n"
            "Examples (their object ids belong to other data; use the ids listed under Objects):\n"
            + "".join(f"Request: {t['request']}\n```python\n{bench.gold(t)}```\n" for t in chosen.values()))


def resident(bench: Bench, tasks: list[dict], out: Path, extra: str = "", label: str = "resident") -> dict:
    live = GpuSession.attach()
    model = live.status()["model"]["model_id"]
    first, final, seconds, records = [], [], [], []
    for number, task in enumerate(tasks):
        messages = bench.messages(task)
        messages[0]["content"] += extra
        for attempt in range(1, 4):
            started = time.perf_counter()
            reply = live._request("generate", {"messages": messages, "max_tokens": 600, "temperature": 0.0,
                                               "request_id": f"eval-{int(time.time())}-{number}-{attempt}"})
            seconds.append(time.perf_counter() - started)
            code = extract(reply["text"])
            score = bench.score(task, code)
            if attempt == 1:
                first.append(score)
            problem = score["rejected"] or score.get("problem")
            if not problem:   # the product only retries cells that fail validation; a wrong answer is not retried
                break
            messages = [*messages, {"role": "assistant", "content": reply["text"]},
                        {"role": "user", "content": f"That cell is invalid: {problem}. Send a corrected cell."}]
        final.append(score)
        records.append({"id": task["id"], "attempts": attempt, "reward": score["reward"], "code": code})
    (out / f"{label}-records.json").write_text(json.dumps(records, indent=1))
    return {"model": model, "one_attempt": summary(first, tasks), "up_to_three_attempts": summary(final, tasks),
            "median_generation_s": round(statistics.median(seconds), 3)}


def add_lora(model, rank: int = 16, alpha: int = 32) -> list:
    """LoRA (Hu et al. 2021) on every linear layer but the output head; the base weights are frozen."""
    import torch

    class LoRA(torch.nn.Module):
        def __init__(self, base):
            super().__init__()
            self.base, self.scale = base, alpha / rank
            self.a = torch.nn.Parameter(torch.empty(rank, base.in_features, device="cuda"))
            self.b = torch.nn.Parameter(torch.zeros(base.out_features, rank, device="cuda"))
            torch.nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))

        def forward(self, x):
            y = self.base(x)
            return y + self.scale * torch.nn.functional.linear(torch.nn.functional.linear(x.float(), self.a), self.b).to(y.dtype)

    for parameter in model.parameters():
        parameter.requires_grad_(False)
    adapters = []
    for module in list(model.modules()):
        for name, child in list(module.named_children()):
            if isinstance(child, torch.nn.Linear) and name != "lm_head":
                wrapped = LoRA(child)
                setattr(module, name, wrapped)
                adapters.append(wrapped)
    return adapters


def small_handwritten(bench: Bench, tasks: list[dict], checkpoint: Path, out: Path) -> dict:
    """The saved adapter on the hand-written requests."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(SMALL)
    model = AutoModelForCausalLM.from_pretrained(SMALL, dtype=torch.bfloat16).to("cuda").eval()
    torch.manual_seed(7)
    adapters = add_lora(model)
    saved = torch.load(checkpoint, weights_only=True)["adapters"]
    with torch.no_grad():
        for parameter, value in zip([p for a in adapters for p in (a.a, a.b)], saved, strict=True):
            parameter.copy_(value.cuda())
    scores, records = [], []
    for task in tasks:
        messages = bench.messages(task)
        batch = tokenizer(f"{messages[0]['content']}\nRequest: {task['request']}\n```python\n", return_tensors="pt").to("cuda")
        with torch.no_grad():
            made = model.generate(**batch, max_new_tokens=220, do_sample=False, pad_token_id=tokenizer.eos_token_id,
                                  stop_strings=["\n```"], tokenizer=tokenizer)
        code = extract("```python\n" + tokenizer.decode(made[0, batch["input_ids"].shape[1]:], skip_special_tokens=True))
        scores.append(bench.score(task, code))
        records.append({"id": task["id"], "request": task["request"], "correct": scores[-1]["parts"]["correct"], "code": code})
    (out / "handwritten-small-records.json").write_text(json.dumps(records, indent=1))
    return summary(scores, tasks)


def small(bench: Bench, splits: dict, out: Path, args) -> dict:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(7)
    random.seed(7)
    tokenizer = AutoTokenizer.from_pretrained(SMALL)
    tokenizer.padding_side = "left"
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(SMALL, dtype=torch.bfloat16).to("cuda")
    model.config.use_cache = True

    adapters = add_lora(model)
    weights = [p for a in adapters for p in (a.a, a.b)]
    result = {"model": SMALL, "lora": {"rank": 16, "alpha": 32, "modules": len(adapters), "parameters": sum(p.numel() for p in weights)}}

    def prompt_of(task):
        messages = bench.messages(task)
        return f"{messages[0]['content']}\nRequest: {task['request']}\n```python\n"

    def generate(prompts, **kwargs):
        batch = tokenizer(prompts, return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            made = model.generate(**batch, max_new_tokens=220, pad_token_id=pad, stop_strings=["\n```"], tokenizer=tokenizer, **kwargs)
        return batch, made

    def answers(made, width):
        return [extract("```python\n" + tokenizer.decode(row[width:], skip_special_tokens=True)) for row in made]

    def evaluate(tasks, label):
        model.eval()
        scores, codes = [], []
        for start in range(0, len(tasks), 10):
            chunk = tasks[start:start + 10]
            batch, made = generate([prompt_of(t) for t in chunk], do_sample=False)
            for task, code in zip(chunk, answers(made, batch["input_ids"].shape[1])):
                scores.append(bench.score(task, code))
                codes.append({"id": task["id"], "reward": scores[-1]["reward"], "code": code})
        (out / f"small-{label}-records.json").write_text(json.dumps(codes, indent=1))
        return summary(scores, tasks)

    def save(step):
        torch.save({"step": step, "adapters": [p.detach().cpu() for p in weights], "optimizer": optimizer.state_dict()}, out / "checkpoint.pt")

    result["untrained"] = evaluate(splits["test"], "untrained")
    (out / "small.json").write_text(json.dumps(result, indent=1))

    # -- supervised LoRA fine-tuning ----------------------------------------------------------------------------------------------
    examples = []
    for task in splits["train"]:
        prompt = tokenizer(prompt_of(task))["input_ids"]
        target = tokenizer(bench.gold(task) + "```")["input_ids"] + [tokenizer.eos_token_id]
        examples.append((prompt, target))

    def loss_of(batch):
        width = max(len(p) + len(t) for p, t in batch)
        ids = torch.full((len(batch), width), pad, device="cuda")
        labels, mask = torch.full_like(ids, -100), torch.zeros_like(ids)
        for row, (prompt, target) in enumerate(batch):
            full = torch.tensor(prompt + target, device="cuda")
            ids[row, :len(full)], mask[row, :len(full)] = full, 1
            labels[row, len(prompt):len(full)] = full[len(prompt):]
        return model(input_ids=ids, attention_mask=mask, labels=labels, use_cache=False).loss

    optimizer = torch.optim.AdamW(weights, lr=args.sft_lr)
    order, step, losses, started = list(range(len(examples))), 0, [], time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    model.train()
    for epoch in range(args.epochs):
        random.shuffle(order)
        for start in range(0, len(order), 8):
            loss = loss_of([examples[i] for i in order[start:start + 8]])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(weights, 1.0)
            optimizer.step()
            optimizer.zero_grad()
            losses.append(float(loss.detach()))
            step += 1
            if step == 20:   # resume check: what was written must be what is read back
                save(step)
                state = torch.load(out / "checkpoint.pt", weights_only=True)
                same = state["step"] == step and all(torch.equal(a, p.detach().cpu()) for a, p in zip(state["adapters"], weights))
                with torch.no_grad():
                    for p, a in zip(weights, state["adapters"]):
                        p.copy_(a.cuda())
                optimizer.load_state_dict(state["optimizer"])
                result["checkpoint_resume"] = "PASS" if same else "FAIL"
    save(step)
    result["sft"] = {"examples": len(examples), "epochs": args.epochs, "steps": step, "loss_first10": round(statistics.mean(losses[:10]), 4),
                     "loss_last10": round(statistics.mean(losses[-10:]), 4), "seconds": round(time.perf_counter() - started, 1),
                     "peak_gpu_mib": torch.cuda.max_memory_allocated() // 2**20}
    result["after_sft"] = evaluate(splits["test"], "sft")
    result["after_sft_val"] = evaluate(splits["val"], "sft-val")
    (out / "small.json").write_text(json.dumps(result, indent=1))

    # -- GRPO proof run: group rewards from execution, clipped ratio is 1 with one update per rollout set, KL to the SFT policy ----
    reference = [p.detach().clone() for p in weights]
    optimizer = torch.optim.AdamW(weights, lr=args.grpo_lr)

    def logprobs(ids, width):
        logits = model(input_ids=ids, attention_mask=(ids != pad).long(), use_cache=False).logits[:, :-1].float()
        return torch.log_softmax(logits, -1)[:, width - 1:]

    history, started = [], time.perf_counter()
    for number, task in enumerate(random.sample(splits["train"], args.grpo_steps)):
        model.eval()
        batch, made = generate([prompt_of(task)], do_sample=True, temperature=0.9, top_p=0.95, num_return_sequences=6)
        width = batch["input_ids"].shape[1]
        rewards = torch.tensor([bench.score(task, c)["reward"] for c in answers(made, width)], device="cuda")
        history.append(float(rewards.mean()))
        if float(rewards.std()) < 1e-6:
            continue
        advantages = (rewards - rewards.mean()) / (rewards.std() + 1e-4)
        completion = made[:, width:]
        keep = (completion != pad).float()
        current = logprobs(made, width)
        with torch.no_grad():
            saved = [p.detach().clone() for p in weights]
            for p, r in zip(weights, reference):
                p.copy_(r)
            before = logprobs(made, width)
            for p, s in zip(weights, saved):
                p.copy_(s)
        chosen = current.gather(-1, completion.unsqueeze(-1)).squeeze(-1)
        sequence = (chosen * keep).sum(1) / keep.sum(1)
        kl = ((current.exp() * (current - before)).sum(-1) * keep).sum() / keep.sum()
        (-(advantages * sequence).mean() + 0.1 * kl).backward()
        torch.nn.utils.clip_grad_norm_(weights, 1.0)
        optimizer.step()
        optimizer.zero_grad()
    save(step + args.grpo_steps)
    result["grpo"] = {"prompts": args.grpo_steps, "rollouts": 6, "mean_rollout_reward_first20": round(statistics.mean(history[:20]), 4),
                      "mean_rollout_reward_last20": round(statistics.mean(history[-20:]), 4), "seconds": round(time.perf_counter() - started, 1),
                      "peak_gpu_mib": torch.cuda.max_memory_allocated() // 2**20}
    result["after_grpo"] = evaluate(splits["test"], "grpo")
    result["after_grpo_val"] = evaluate(splits["val"], "grpo-val")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("what", choices=["baseline-resident", "small", "handwritten"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--sft-lr", type=float, default=2e-4)
    parser.add_argument("--grpo-lr", type=float, default=3e-5)
    parser.add_argument("--grpo-steps", type=int, default=120)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    splits = {name: make_split(name, size) for name, size in SIZES.items()}
    with tempfile.TemporaryDirectory(prefix="atc-") as folder:
        session = GpuSession.start(folder, data_backend="pandas", model_backend="mock", wait_s=120)
        try:
            bench = Bench(session, Path(folder) / "tables")
            gold = [bench.score(t, bench.gold(t)) for split in splits.values() for t in split]
            verified = sum(s["reward"] == 1.0 for s in gold)
            dataset = {"sizes": {k: len(v) for k, v in splits.items()}, "execution_verified": verified}
            if verified != len(gold):
                raise SystemExit(f"only {verified} of {len(gold)} gold cells verify; fix the generator before measuring anything")
            if args.what == "handwritten":
                tasks = handwritten()
                if not all(bench.score(t, bench.gold(t))["reward"] == 1.0 for t in tasks):
                    raise SystemExit("a hand-written reference does not verify")
                result = {"requests": len(tasks),
                          "resident_product_prompt": resident(bench, tasks, args.out, label="handwritten-resident"),
                          "resident_few_shot": resident(bench, tasks, args.out, few_shot(bench, splits["train"]), "handwritten-few-shot"),
                          "small_fine_tuned": small_handwritten(bench, tasks, args.out / "checkpoint.pt", args.out)}
                (args.out / "handwritten.json").write_text(json.dumps(result, indent=1))
                print(json.dumps(result, indent=1))
                return
            (args.out / "dataset.jsonl").write_text("".join(
                json.dumps({**t, "gold": bench.gold(t), "messages": bench.messages(t)}) + "\n" for split in splits.values() for t in split))
            name = "resident" if args.what == "baseline-resident" else "small"
            if name == "resident":
                result = {"product_prompt": resident(bench, splits["test"], args.out),
                          "few_shot_prompt": resident(bench, splits["test"], args.out, few_shot(bench, splits["train"]), "resident-few-shot")}
            else:
                result = small(bench, splits, args.out, args)
            (args.out / f"{name}.json").write_text(json.dumps({"dataset": dataset, **result}, indent=1))
            print(json.dumps({"dataset": dataset, **result}, indent=1))
        finally:
            session.shutdown()


if __name__ == "__main__":
    main()
