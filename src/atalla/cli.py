"""Command line interface. Exit codes: 0 ok, 1 failure, 2 invalid input, 3 refused."""

import functools
import json
import sys
from pathlib import Path
from typing import Annotated, Optional

import typer
import yaml

from . import __version__
from .builder import Pipeline
from .capabilities import registry
from .config import cpu_only
from .core import executor, graph, planner
from .datasets import ingestion, profiling
from .datasets.ingestion import Dataset
from .engines import duckdb_sql
from .exceptions import AtallaError, PipelineValidationError, SecurityError
from .integrations import marimo as marimo_export
from .quality.assess import assess

app = typer.Typer(no_args_is_help=True, add_completion=False,
                  help="Atalla: from raw data to AI-ready datasets.")
dataset_app = typer.Typer(no_args_is_help=True, help="Inspect and transform one dataset.")
sql_app = typer.Typer(no_args_is_help=True, help="Restricted read-only SQL.")
pipeline_app = typer.Typer(no_args_is_help=True, help="Validate, plan, run and export pipelines.")
report_app = typer.Typer(no_args_is_help=True, help="Quality reports.")
runtime_app = typer.Typer(no_args_is_help=True, help="Atalla runtime for Studio.")
mcp_app = typer.Typer(no_args_is_help=True, help="MCP server for AI agents.")
schema_app = typer.Typer(no_args_is_help=True, help="Shared JSON Schemas.")
env_app = typer.Typer(no_args_is_help=True, help="Read-only environment inventory and dependency planning.")
for name, group in (("dataset", dataset_app), ("sql", sql_app), ("pipeline", pipeline_app),
                    ("report", report_app), ("runtime", runtime_app), ("mcp", mcp_app),
                    ("schema", schema_app), ("env", env_app)):
    app.add_typer(group, name=name)

Json = Annotated[bool, typer.Option("--json", help="Machine-readable JSON output.")]
File = Annotated[Path, typer.Argument(help="CSV, JSONL, Parquet or Arrow file.")]
Out = Annotated[Path, typer.Option("--output", "-o", help="New output file.")]
Spec = Annotated[Path, typer.Argument(help="Pipeline specification (.json or .yaml).")]
Work = Annotated[Optional[Path], typer.Option(
    "--workspace", "-w", help="Folder that bounds all file access (default: the spec's folder).")]


def command(group, name):
    """Register a command and turn Atalla errors into messages and exit codes."""
    def decorate(function):
        @functools.wraps(function)
        def wrapper(*args, **kwargs):
            try:
                return function(*args, **kwargs)
            except PipelineValidationError as error:
                for problem in error.problems:
                    typer.echo(f"error: {problem}", err=True)
                raise typer.Exit(2)
            except SecurityError as error:
                typer.echo(f"refused: {error}", err=True)
                raise typer.Exit(3)
            except (AtallaError, OSError, yaml.YAMLError, json.JSONDecodeError) as error:
                typer.echo(f"error: {error}", err=True)
                raise typer.Exit(1)
        return group.command(name)(wrapper)
    return decorate


def emit(value, as_json: bool, text: str | None = None):
    if as_json or text is None:
        typer.echo(json.dumps(value, indent=2, default=str))
    else:
        typer.echo(text)


def load_spec(path: Path) -> dict:
    data = yaml.safe_load(path.read_text())
    if not isinstance(data, dict):
        raise PipelineValidationError(["the specification must be a mapping"])
    return data


@app.callback(invoke_without_command=True)
def root(version: Annotated[bool, typer.Option("--version", help="Show the version.")] = False):
    if version:
        typer.echo(__version__)
        raise typer.Exit()


@command(app, "doctor")
def doctor(as_json: Json = False):
    """Check that the CPU engines work on this machine."""
    checks = {"python": sys.version.split()[0], "cpu_only": cpu_only()}
    ok = sys.version_info >= (3, 13)
    for name in ("duckdb", "polars", "pyarrow", "pydantic", "sqlglot"):
        try:
            checks[name] = __import__(name).__version__
        except ImportError:
            checks[name], ok = "MISSING", False
    checks["ok"] = ok
    emit(checks, as_json, "\n".join(f"{k:10} {v}" for k, v in checks.items()))
    if not ok:
        raise typer.Exit(1)


@command(app, "capabilities")
def capabilities_command(
    smoke_test: Annotated[bool, typer.Option(help="Run GPU smoke tests (GPU machines only).")] = False,
    as_json: Json = False,
):
    """Report which engines are usable and why the others are not."""
    result = registry(smoke_test)
    emit(result, as_json, "\n".join(
        f"{n:12} {c['status']:14} {c['version'] or '-':10} {c['reason'] or ''}" for n, c in result.items()))


@command(dataset_app, "inspect")
def inspect_command(path: File, rows: Annotated[int, typer.Option(help="Preview rows.")] = 5,
                    as_json: Json = False):
    """Show schema and the first rows."""
    frame = ingestion.read(path, limit=rows)
    value = {"schema": profiling.schema(frame), "rows": json.loads(frame.write_json())}
    emit(value, as_json, str(frame))


@command(dataset_app, "profile")
def profile_command(path: File, as_json: Json = False):
    """Column statistics, missing values and duplicates."""
    result = profiling.profile(ingestion.read(path))
    emit(result, as_json, "\n".join(
        [f"rows {result['rows']}, duplicate rows {result['duplicate_rows']}"]
        + [f"{c['name']:24} {c['dtype']:12} nulls={c['nulls']}" for c in result["column_stats"]]))


@command(dataset_app, "validate")
def validate_command(
    path: File,
    not_null: Annotated[Optional[list[str]], typer.Option(help="Column that must not be null.")] = None,
    unique: Annotated[Optional[list[str]], typer.Option(help="Column that must be unique.")] = None,
    as_json: Json = False,
):
    """Check rules without modifying anything. Exit 1 if a rule fails."""
    from .quality.checks import rule_mask

    frame = ingestion.read(path)
    results = [
        {"column": c, "rule": rule, "failed": int((~rule_mask(frame, c, rule)).sum())}
        for rule, columns in (("not_null", not_null), ("unique", unique)) for c in columns or []
    ]
    emit({"rows": frame.height, "rules": results}, as_json,
         "\n".join(f"{r['column']} {r['rule']}: {r['failed']} failed" for r in results) or "no rules given")
    if any(r["failed"] for r in results):
        raise typer.Exit(1)


def _transform(path: Path, output: Path, as_json: bool, build):
    output = output.resolve()
    workspace = Path(
        __import__("os").path.commonpath([path.resolve().parent, output.parent]))
    pipeline = build(Pipeline().load(Dataset.from_file(path))).export(
        output.relative_to(workspace).as_posix())
    result = pipeline.execute(workspace)
    emit(result, as_json,
         f"{result['original_rows']} rows in, {result['final_rows']} out -> {output}\n"
         f"manifest: {workspace / result['manifest']}")


@command(dataset_app, "deduplicate")
def deduplicate_command(path: File, output: Out,
                        column: Annotated[Optional[list[str]], typer.Option(help="Key column.")] = None,
                        as_json: Json = False):
    """Remove exact duplicates; removed rows are listed in a rejection manifest."""
    _transform(path, output, as_json, lambda p: p.remove_duplicates(column))


@command(dataset_app, "redact")
def redact_command(path: File, output: Out,
                   column: Annotated[Optional[list[str]], typer.Option(help="Text column.")] = None,
                   as_json: Json = False):
    """Mask pattern-matched sensitive information (not full anonymization)."""
    _transform(path, output, as_json, lambda p: p.redact_pii(column))


@command(dataset_app, "export")
def export_command(path: File, output: Out, as_json: Json = False):
    """Convert to Parquet, JSONL or CSV with a manifest."""
    _transform(path, output, as_json, lambda p: p)


@command(sql_app, "query")
def query_command(
    sql: Annotated[str, typer.Argument(help="One SELECT statement.")],
    table: Annotated[list[str], typer.Option("--table", "-t", help="name=path, repeatable.")],
    max_rows: Annotated[int, typer.Option(help="Row limit.")] = 100,
    timeout: Annotated[int, typer.Option(help="Seconds.")] = 60,
    as_json: Json = False,
):
    """Run a restricted query over the named files."""
    tables = {}
    for item in table:
        name, separator, raw = item.partition("=")
        if not separator:
            raise PipelineValidationError([f"--table needs name=path, got {item!r}"])
        path = Path(raw).resolve()
        tables[name] = (str(path), ingestion.detect_format(path))
    result = duckdb_sql.query(sql, tables, max_rows=max_rows, timeout=timeout)
    lines = ["\t".join(c["name"] for c in result["columns"])]
    lines += ["\t".join(map(str, r)) for r in result["rows"]]
    if result["truncated"]:
        lines.append(f"... truncated at {max_rows} rows")
    emit(result, as_json, "\n".join(lines))


@command(pipeline_app, "validate")
def pipeline_validate(spec: Spec, as_json: Json = False):
    """Check the specification and print the execution order."""
    order = graph.validate(graph.parse(load_spec(spec)))
    emit({"valid": True, "order": order}, as_json, "valid: " + " -> ".join(order))


@command(pipeline_app, "plan")
def pipeline_plan(spec: Spec, workspace: Work = None, as_json: Json = False):
    """Show steps and backends without running."""
    result = planner.plan(load_spec(spec), workspace or spec.resolve().parent)
    emit(result, as_json, "\n".join(
        [f"{s['step']}. {s['node_id']} ({s['op']}) on {s['backend']}" for s in result["steps"]]
        + result["problems"]))
    if not result["runnable"]:
        raise typer.Exit(1)


@command(pipeline_app, "run")
def pipeline_run(spec: Spec, workspace: Work = None, as_json: Json = False):
    """Execute the pipeline."""
    result = executor.execute(load_spec(spec), workspace or spec.resolve().parent)
    emit(result, as_json, f"{result['original_rows']} rows in, {result['final_rows']} exported, "
         f"{result['rejected_total']} rejected\nmanifest: {result['manifest']}")


@command(pipeline_app, "export-marimo")
def pipeline_export(spec: Spec, output: Out, as_json: Json = False):
    """Write a marimo notebook that runs this pipeline when asked."""
    with open(output, "x") as handle:
        handle.write(marimo_export.export(load_spec(spec)))
    emit({"notebook": str(output)}, as_json, f"wrote {output}")


@command(report_app, "generate")
def report_generate(path: File,
                    text_column: Annotated[Optional[str], typer.Option(help="For near-duplicates.")] = None,
                    label_column: Annotated[Optional[str], typer.Option(help="For class balance.")] = None,
                    as_json: Json = False):
    """Assess a dataset without changing it."""
    result = assess(path, label_column, text_column)
    profile = result["profile"]
    emit(result, as_json, "\n".join([
        f"rows: {profile['rows']}", f"duplicate rows: {profile['duplicate_rows']}",
        f"sensitive-information candidates: {result['pii_candidates'] or 'none matched'}",
        f"near-duplicate pairs: {len(result['near_duplicates'] or [])}",
    ]))


@command(runtime_app, "serve")
def serve_command(
    workspace: Annotated[Path, typer.Option("--workspace", "-w", help="Data folder.")],
    port: Annotated[int, typer.Option(help="Loopback port.")] = 8765,
    frontend: Annotated[Optional[Path], typer.Option(help="Static Studio build (out/).")] = None,
    allow_origin: Annotated[Optional[list[str]], typer.Option(
        help="Extra browser origin, e.g. a dev server.")] = None,
    mock_chat: Annotated[bool, typer.Option("--mock-chat", help="Enable the MOCKED chat engine (fixed text, labeled MOCKED; for UI development only).")] = False,
    chat_engine: Annotated[str, typer.Option("--chat-engine", help="none, mock or vllm. vllm loads the real vLLM engine (needs an SM 12.0 GPU and the Atalla vLLM build); a refusal leaves chat OFFLINE.")] = "none",
    chat_model: Annotated[Optional[str], typer.Option("--chat-model", help="Allow-listed model id for --chat-engine vllm or molab-pair.")] = None,
    molab_pair: Annotated[bool, typer.Option("--molab-pair", help="Use the paired molab GPU notebook (official `marimo pair`) for GPU analytics and the chat model. Pairing details are read from ~/.config/atalla/pair.")] = False,
    pair_dir: Annotated[Optional[Path], typer.Option("--pair-dir", help="Folder with session.json and marimo.token (default ~/.config/atalla/pair).")] = None,
    molab_sdk_src: Annotated[Optional[str], typer.Option("--molab-sdk-src", help="Development only: an SDK source folder on the notebook host (absolute, under /marimo). Normally the installed wheel is used.")] = None,
    molab_overlay: Annotated[Optional[str], typer.Option("--molab-overlay", help="RAPIDS overlay folder on the notebook host (absolute, under /marimo).")] = None,
    molab_extra_overlay: Annotated[Optional[list[str]], typer.Option("--molab-extra-overlay", help="Further overlay folders on the notebook host.")] = None,
    open_studio: Annotated[bool, typer.Option("--open", help="Open the connect link for the first --allow-origin Studio in the default browser.")] = False,
    server_backend: Annotated[str, typer.Option("--server", help="HTTP backend: 'legacy' (stdlib, default) or 'asgi' (FastAPI + uvicorn; pip install 'atalla-ai[runtime-api]').")] = "legacy",
):
    """Start the runtime API on 127.0.0.1 and print a one-time session link."""
    from .exceptions import EngineUnavailableError
    from .inference.engine import create_chat_engine
    from .runtime.api import create_server

    engine = None
    bridge = None
    if molab_pair:
        from .inference import models
        from .runtime.molab_bridge import BridgeConfig, MolabBridge, PairChatEngine, PairSession, PairTransport

        try:
            bridge = MolabBridge(PairTransport(PairSession.load(pair_dir), reload=lambda: PairSession.load(pair_dir)),
                                 BridgeConfig(molab_sdk_src, molab_overlay, tuple(molab_extra_overlay or ())))
            engine = PairChatEngine(bridge, chat_model or "Qwen/Qwen3.5-4B")
            typer.echo("molab: pairing found; the GPU is contacted only when Studio asks (status, analytics jobs, model load)")
        except EngineUnavailableError as error:
            typer.echo(f"molab: not available: {error}")
    else:
        try:
            engine = create_chat_engine("mock" if mock_chat else chat_engine, chat_model)
        except EngineUnavailableError as error:
            typer.echo(f"chat: engine refused, chat stays OFFLINE: {error}")
    if engine is not None and molab_pair:
        pass
    elif engine is not None:
        typer.echo("chat: MOCKED engine enabled (not a model)" if (mock_chat or chat_engine == "mock") else "chat: real vLLM engine loaded (replies are UNVERIFIED until evidence)")
    if server_backend not in ("legacy", "asgi"):
        raise typer.BadParameter("--server must be legacy or asgi")
    try:
        server, guard = create_server(workspace, port, frontend, tuple(allow_origin or ()), chat_engine=engine, bridge=bridge, backend=server_backend)
    except ImportError:
        typer.echo("The ASGI backend needs FastAPI and uvicorn: pip install 'atalla-ai[runtime-api]'. The default --server legacy needs nothing extra.")
        raise typer.Exit(2) from None
    guard.on_rotate = lambda token: typer.echo(f"Session token rotated (signed out in Studio). New session token: {token}")
    typer.echo(f"Atalla runtime on http://127.0.0.1:{port} (workspace {workspace})")
    if frontend:
        typer.echo(f"Open: http://127.0.0.1:{port}/app#token={guard.token}")
    else:
        typer.echo(f"Session token: {guard.token}")
        hosted = next((o for o in allow_origin or () if o.startswith("https://")), None)
        if hosted:
            link = f"{hosted.rstrip('/')}/app/analytics#token={guard.token}&runtime=http://127.0.0.1:{port}"
            typer.echo(f"Connect Studio with one click: {link}")
            if open_studio:
                import webbrowser

                webbrowser.open(link)
    typer.echo("The token grants access to this workspace. Press Ctrl+C to stop.")
    sys.stdout.flush()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()


@command(runtime_app, "doctor")
def doctor_command(
    port: Annotated[int, typer.Option(help="Loopback port the runtime should be on.")] = 8765,
    pair_dir: Annotated[Optional[Path], typer.Option("--pair-dir", help="Folder with session.json and marimo.token.")] = None,
):
    """Say which part of Studio -> runtime -> molab GPU is not working, and what to do. Prints no token or URL."""
    from .runtime.doctor import diagnose

    results = diagnose(port, pair_dir)
    for item in results:
        typer.echo(f"{'OK ' if item['ok'] else 'FIX'}  {item['check']}: {item['detail']}")
    if not all(item["ok"] for item in results):
        raise typer.Exit(1)


@command(mcp_app, "serve")
def mcp_serve(workspace: Annotated[Path, typer.Option("--workspace", "-w", help="Data folder.")]):
    """Serve the fixed Atalla tool set over stdio."""
    from .integrations.mcp import serve

    serve(workspace)


@command(schema_app, "export")
def schema_export(directory: Annotated[Path, typer.Argument(help="Target folder.")]):
    """Write pipeline.schema.json and operations.json."""
    from .core.contracts import write_schemas

    write_schemas(directory)
    typer.echo(f"wrote schemas to {directory}")


def _env_done(result, as_json: bool = True):
    payload, code = result
    typer.echo(json.dumps(payload, indent=2, default=str))
    if code:
        raise typer.Exit(code)


@command(env_app, "snapshot")
def env_snapshot(output: Annotated[Optional[Path], typer.Option("--output", "-o", help="New JSON file.")] = None,
                 no_gpu: Annotated[bool, typer.Option("--no-gpu", help="Skip nvidia-smi and the CuPy runtime probe.")] = False,
                 pip_check: Annotated[bool, typer.Option("--pip-check", help="Also run `pip check` (read-only).")] = False):
    """Inventory this environment (read-only; no installs, no environment dump)."""
    from .compatibility import commands

    _env_done(commands.snapshot(with_gpu=not no_gpu, pip_check=pip_check, output=output))


@command(env_app, "diff")
def env_diff(before: Path, after: Path):
    """Compare two snapshots. Exit 0 identical, 1 different, 2 invalid."""
    from .compatibility import commands

    _env_done(commands.diff(before, after))


@command(env_app, "plan")
def env_plan(baseline: Path, report: Annotated[Path, typer.Argument(help="`pip install --dry-run --report` JSON.")],
             requirement: Annotated[list[str], typer.Option("--require", "-r", help="Requested requirement (repeatable).")],
             extra_host: Annotated[list[str], typer.Option("--allow-host", help="Extra https index host (default: PyPI only).")] = [],
             nvidia_index: Annotated[bool, typer.Option("--nvidia-index", help="Allow pypi.nvidia.com for NVIDIA/RAPIDS package names only.")] = False,
             plan_out: Annotated[Optional[Path], typer.Option("--plan-out", help="Write the plan record for check-plan/install.")] = None):
    """Verify a pip dry-run report against a baseline snapshot. Exit 0 accept, 3 blocked or unverified."""
    from .compatibility import commands

    _env_done(commands.plan(baseline, report, requirement, extra_host, nvidia_index, plan_out))


@command(env_app, "check-plan")
def env_check_plan(plan: Path, current: Annotated[Path, typer.Argument(help="Fresh snapshot of the environment to install into.")],
                   report: Path, requirement: Annotated[list[str], typer.Option("--require", "-r")],
                   max_age: Annotated[int, typer.Option("--max-age", help="Seconds a plan stays usable.")] = 3600):
    """Is an accepted plan still fresh, for this exact environment and these exact artifacts? Exit 0 yes, 3 no."""
    from .compatibility import commands

    _env_done(commands.check_plan(plan, current, report, requirement, max_age))


@command(env_app, "install")
def env_install(plan: Path, report: Path, requirement: Annotated[list[str], typer.Option("--require", "-r")],
                confirm_install: Annotated[bool, typer.Option("--confirm-install", help="Required: this changes the current environment.")] = False,
                max_age: Annotated[int, typer.Option("--max-age")] = 3600):
    """Install a verified plan: hashed wheels only, --no-deps, no rollback. Exit 0 installed, 1 failed clean, 3 refused, 4 dirty."""
    from .compatibility import commands

    _env_done(commands.install(plan, report, requirement, confirm_install, max_age))


@command(env_app, "verify")
def env_verify(snapshot: Path):
    """Validate a snapshot document and its fingerprint."""
    from .compatibility import commands

    _env_done(commands.verify(snapshot))


@command(env_app, "validate-evidence")
def env_validate_evidence(evidence: Path, snapshot: Annotated[Optional[Path], typer.Option("--snapshot")] = None,
                          sdk_commit: Annotated[Optional[str], typer.Option("--sdk-commit")] = None):
    """Check that GPU evidence is admissible (identity, snapshot, backends). Never grants a gate."""
    from .compatibility import commands

    _env_done(commands.validate_evidence(evidence, snapshot, sdk_commit))


@command(env_app, "profiles")
def env_profiles():
    """Print the profile manifest (channels, operations, evidence state)."""
    from .compatibility import commands

    _env_done(commands.profile_manifest())


@command(env_app, "report")
def env_report(catalog: Annotated[Optional[Path], typer.Option("--catalog")] = None,
               resolutions: Annotated[Optional[Path], typer.Option("--resolutions")] = None,
               attempts: Annotated[Optional[Path], typer.Option("--attempts")] = None):
    """Compute metrics A (planner), B (metadata readiness) and C (real GPU first attempts) with denominators."""
    from .compatibility import commands

    _env_done(commands.report(catalog, resolutions, attempts))


@command(env_app, "resolve")
def env_resolve(snapshot: Path, output: Annotated[Path, typer.Option("--output", "-o")],
                requirement: Annotated[list[str], typer.Option("--require", "-r")] = [],
                profile: Annotated[Optional[str], typer.Option("--profile", help="A profile from `env profiles`.")] = None,
                nvidia_index: Annotated[bool, typer.Option("--nvidia-index")] = False,
                modeled: Annotated[bool, typer.Option("--modeled", help="This host is NOT the snapshot's environment: predict only (never installable).")] = False):
    """Dry-run plan with pip's resolver (baseline pinned, nothing installed), then verify it. Exit 0 accept, 1 resolver failed, 3 blocked/unverified."""
    from .compatibility import commands

    _env_done(commands.resolve(snapshot, requirement, profile, nvidia_index, output, modeled))


@command(env_app, "scan")
def env_scan(snapshot: Path, output: Annotated[Path, typer.Option("--output", "-o")],
             scope: Annotated[str, typer.Option("--scope", help="critical (daily) or full (weekly).")] = "critical",
             cache: Annotated[Optional[Path], typer.Option("--cache", help="ETag cache file (read and written).")] = None,
             max_requests: Annotated[int, typer.Option("--max-requests")] = 1500,
             no_nvidia: Annotated[bool, typer.Option("--no-nvidia")] = False,
             no_github: Annotated[bool, typer.Option("--no-github")] = False,
             platform_managed: Annotated[Optional[list[str]], typer.Option("--platform-managed", help="Distribution known to be installed by the platform, not from a public index. Declare only what was verified from installed metadata.")] = None):
    """Read upstream package metadata (PyPI, NVIDIA index, GitHub releases). Never installs. Exit 1 if the scan is incomplete."""
    from .compatibility import commands

    if scope not in ("critical", "full"):
        raise PipelineValidationError(["scope must be critical or full"])
    _env_done(commands.scan(snapshot, scope, cache, output, max_requests, not no_nvidia, not no_github, tuple(platform_managed or ())))


@command(env_app, "drift")
def env_drift(current: Path, snapshot: Path, output: Annotated[Path, typer.Option("--output", "-o")],
              previous: Annotated[Optional[Path], typer.Option("--previous")] = None):
    """Compare a scan with the previous scan and the observed snapshot. Exit 1 when warnings exist."""
    from .compatibility import commands

    _env_done(commands.drift(previous, current, snapshot, output))


@command(env_app, "recover")
def env_recover(open_issues: Path, events: Path, scan: Path):
    """Plan which open automated issues the current scan resolves (JSON list of {number,title,body}). Does not close anything."""
    from .compatibility import commands

    _env_done(commands.recover(open_issues, events, scan))


@command(env_app, "issues")
def env_issues(events: Path, existing: Annotated[Optional[Path], typer.Option("--existing", help="JSON list of filed fingerprints and/or issues {title,body,state}.")] = None,
               max_new: Annotated[int, typer.Option("--max-new")] = 5):
    """Plan deduplicated, bounded issue proposals from drift events (does not create anything)."""
    from .compatibility import commands

    _env_done(commands.issues(events, existing, max_new))


@command(env_app, "doctor")
def env_doctor():
    """Summarise this environment's health from a read-only snapshot."""
    from .compatibility import commands, inventory, schema

    doc = inventory.collect_live(with_gpu=False, with_pip_check=True)
    problems = schema.validate_snapshot(doc)
    report = {"fingerprint": doc["fingerprint"], "distributions": len(doc["distributions"]),
              "duplicates": doc["duplicates"], "pip_check": doc["pip_check"], "problems": problems}
    _env_done((report, 0 if not problems and doc["pip_check"]["exit"] == 0 else 1))


def main():
    app()
session_app = typer.Typer(no_args_is_help=True, help="Persistent GPU workspace on a molab notebook host.")
app.add_typer(session_app, name="session")


def _session_call(action):
    from .session import DEFAULT_ROOT, SessionError

    try:
        typer.echo(json.dumps(action(DEFAULT_ROOT), indent=2, default=str))
    except SessionError as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(1) from None


@session_app.command("start")
def session_start():
    """Start (or reconnect to) the supervisor and RAPIDS worker. Objects and the model stay resident until `stop`."""
    from .session import GpuSession

    _session_call(lambda root: GpuSession.start(root).status())


@session_app.command("status")
def session_status():
    """State, objects, model, memory budget and recent jobs."""
    from .session import GpuSession

    _session_call(lambda root: GpuSession(root).status())


@session_app.command("checkpoint")
def session_checkpoint():
    """Write the datasets to Parquet so a new session can restore them."""
    from .session import GpuSession

    _session_call(lambda root: GpuSession(root).checkpoint())


@session_app.command("stop")
def session_stop(checkpoint: bool = typer.Option(False, help="Save the datasets first.")):
    """Unload the model, end the workers and free the GPU."""
    from .session import GpuSession

    _session_call(lambda root: GpuSession(root).shutdown(str(Path(root) / "checkpoint") if checkpoint else None))


