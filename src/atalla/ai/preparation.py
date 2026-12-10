"""RAG chunking and fine-tuning record formats."""

import hashlib

import polars as pl

from ..exceptions import ExecutionError
from ..transforms.tabular import ROW_ID, require


def chunk_text(text: str, max_words: int, overlap: int) -> list[str]:
    words = text.split()
    step = max_words - overlap
    return [
        " ".join(words[i:i + max_words])
        for i in range(0, len(words), step)
        if i == 0 or i + overlap < len(words)
    ]


def rag_chunks(frame, text_column: str, id_column: str | None = None,
               max_words: int = 200, overlap: int = 40, metadata=None) -> pl.DataFrame:
    if not 0 <= overlap < max_words:
        raise ExecutionError("overlap must be smaller than max_words")
    metadata = metadata or []
    require(frame, [text_column, *metadata, *([id_column] if id_column else [])])
    records = []
    for index, row in enumerate(frame.iter_rows(named=True)):
        source = str(row[id_column]) if id_column else str(row.get(ROW_ID, index))
        for position, chunk in enumerate(chunk_text(row[text_column] or "", max_words, overlap)):
            digest = hashlib.sha256(f"{source}\0{position}\0{chunk}".encode()).hexdigest()
            records.append(
                {"chunk_id": digest[:24], "source_id": source, "position": position,
                 "text": chunk, **{m: row[m] for m in metadata}}
            )
    schema = {"chunk_id": pl.String, "source_id": pl.String, "position": pl.Int64,
              "text": pl.String, **{m: frame.schema[m] for m in metadata}}
    return pl.DataFrame(records, schema=schema)


def sft_format(frame, instruction_column: str, response_column: str,
               style: str = "chat", system_prompt: str | None = None,
               keep: list[str] | None = None):
    """Return ``(formatted, rejected)``; rows with a blank side are rejected."""
    keep = [c for c in (keep or []) if c in frame.columns]
    require(frame, [instruction_column, response_column])
    usable = frame.select(
        (pl.col(instruction_column).cast(pl.String).str.strip_chars().fill_null("") != "")
        & (pl.col(response_column).cast(pl.String).str.strip_chars().fill_null("") != "")
    ).to_series()
    good = frame.filter(usable)
    prompts = good[instruction_column].cast(pl.String).to_list()
    answers = good[response_column].cast(pl.String).to_list()
    if style == "instruction":
        out = pl.DataFrame({"instruction": prompts, "response": answers},
                           schema={"instruction": pl.String, "response": pl.String})
    elif style == "chat":
        message = pl.Struct({"role": pl.String, "content": pl.String})
        head = [{"role": "system", "content": system_prompt}] if system_prompt else []
        out = pl.DataFrame(
            {"messages": [
                head + [{"role": "user", "content": p}, {"role": "assistant", "content": a}]
                for p, a in zip(prompts, answers)
            ]},
            schema={"messages": pl.List(message)},
        )
    else:
        raise ExecutionError(f"unknown SFT style {style!r}")
    extra = good.select([c for c in (ROW_ID, *keep) if c in good.columns])
    if extra.width:
        out = pl.concat([out, extra], how="horizontal")
    return out, frame.filter(~usable)
