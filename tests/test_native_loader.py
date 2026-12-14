"""Native loader, ELF inspection and ops, on the CPU. The 'library' is the real host reference built under the true C ABI (memory_space=host).
Nothing here touches CUDA or a GPU; it proves the loader's fail-closed behaviour and the numerics of the host reference through the SDK."""
import hashlib
import math
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from atalla.exceptions import ExecutionError
from atalla.native import NativeManifest, NativeUnavailable, load
from atalla.native import elf, loader, ops
from atalla.transforms import tabular

FIX = Path(__file__).parent / "native_fixtures"
COMMIT = "9da65fc" + "0" * 33


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    compiler = shutil.which("g++")
    if not compiler or sys.platform != "linux":
        pytest.skip("g++ on linux is required")
    out = tmp_path_factory.mktemp("native")
    inc = out / "include"; inc.mkdir(); shutil.copytree(FIX / "atalla_include", inc / "atalla")
    def build_inc(name, *extra):
        target = out / name
        subprocess.run([compiler, "-std=c++17", "-fPIC", "-shared", "-I", str(inc), *extra, str(FIX / "reference.cpp"), str(FIX / "shim.cpp"), "-o", str(target)], check=True)
        target.chmod(0o755)
        return target
    return {"ok": build_inc("libok.so"), "rpath": build_inc("librpath.so", "-Wl,-rpath,/tmp/evil"), "out": out}


def manifest_for(path: Path, **overrides) -> NativeManifest:
    data = path.read_bytes()
    info = elf.inspect(data)
    base = dict(name="atalla-host-ref", sha256=hashlib.sha256(data).hexdigest(), bytes=len(data), abi=1, memory_space="host",
                glibc_max=info.glibc_max or (2, 34), allowed_needed=tuple(info.needed), source_commit=COMMIT)
    base.update(overrides)
    return NativeManifest(**base)


@pytest.fixture(autouse=True)
def fresh_registry():
    loader._loaded.clear()
    yield
    loader._loaded.clear()


def test_import_loads_nothing_and_no_gpu_package():
    code = "import sys, atalla.native; assert atalla.native.loader._loaded == {} and not any(m.split('.')[0] in ('cupy','torch','cuda') for m in sys.modules)"
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env={"PYTHONPATH": os.pathsep.join(sys.path), "PATH": ""})
    assert done.returncode == 0, done.stderr


def test_nothing_is_approved_by_default():
    assert loader.APPROVED == ()
    with pytest.raises(NativeUnavailable, match="no native artifact is approved"):
        load("/anything.so")


def test_elf_inspection_reads_exports_needed_and_versions(built):
    info = elf.inspect(built["ok"].read_bytes())
    assert info.machine == "x86_64" and set(loader.REQUIRED_SYMBOLS) <= info.exports and info.rpath == []
    assert info.glibc_max  # a g++ build records a glibc requirement
    with pytest.raises(Exception):
        elf.inspect(b"not an elf" * 20)
    with pytest.raises(Exception):
        elf.inspect(built["ok"].read_bytes()[:200])  # truncated: section headers fall outside the file


def test_approved_exact_bytes_load_and_numerics_match_the_reference(built):
    manifest = manifest_for(built["ok"])
    library = load(built["ok"], (manifest,))
    assert library.manifest.sha256 == manifest.sha256 and library.cdll._name.startswith("/proc/self/fd/")
    memory = ops.HostMemory()
    same = ops.row_fingerprint(library, [ops.ColumnData(np.array([1, 2, 1], dtype=np.int64)), ops.ColumnData(np.array([7.0, 8.0, 7.0]))], memory)
    assert same[0] == same[2] and same[0] != same[1]
    nan_a, nan_b = np.array([math.nan, np.uint64(0x7FF8000000000001).view(np.float64)]), None
    fp = ops.row_fingerprint(library, [ops.ColumnData(np.array([-0.0, 0.0, math.nan, np.uint64(0x7FF8000000000001).view(np.float64), 1.0]))], memory)
    assert fp[0] == fp[1] and fp[2] == fp[3] and fp[0] != fp[4]                    # -0.0 == +0.0; every NaN is one value
    valid = np.array([True, False, True])
    nulls = ops.row_fingerprint(library, [ops.ColumnData(np.array([0, 0, 0], dtype=np.int32), valid)], memory)
    assert nulls[0] == nulls[2] and nulls[0] != nulls[1]                           # null differs from a real 0
    summary = ops.numeric_scan(library, ops.ColumnData(np.array([1.0, math.nan, math.inf, -math.inf, 50.0, -3.0]), np.array([True, True, True, True, True, False])), 0.0, 10.0, memory)
    assert summary == {"rows": 6, "nulls": 1, "nans": 1, "positive_infinities": 1, "negative_infinities": 1, "below_minimum": 1, "above_maximum": 2}


def test_tamper_and_size_and_hash_are_refused(built, tmp_path):
    manifest = manifest_for(built["ok"])
    data = built["ok"].read_bytes()
    for name, blob in (("flipped", data[:1000] + bytes([data[1000] ^ 1]) + data[1001:]), ("appended", data + b"\0")):
        path = tmp_path / f"{name}.so"; path.write_bytes(blob); path.chmod(0o755)
        with pytest.raises(NativeUnavailable, match="SHA-256 is not an approved"):
            load(path, (manifest,))
    with pytest.raises(NativeUnavailable, match="size differs"):
        load(built["ok"], (manifest_for(built["ok"], bytes=len(data) + 1),))


def test_manifest_mismatches_are_refused(built):
    with pytest.raises(NativeUnavailable, match="ABI version differs"):
        load(built["ok"], (manifest_for(built["ok"], abi=2),))
    with pytest.raises(NativeUnavailable, match="missing exported symbols: atalla_nope"):
        load(built["ok"], (manifest_for(built["ok"], symbols=("atalla_nope", *loader.REQUIRED_SYMBOLS)),))
    with pytest.raises(NativeUnavailable, match="unexpected shared-library dependencies"):
        load(built["ok"], (manifest_for(built["ok"], allowed_needed=()),))
    with pytest.raises(NativeUnavailable, match="newer glibc than its manifest"):
        load(built["ok"], (manifest_for(built["ok"], glibc_max=(2, 1)),))
    with pytest.raises(NativeUnavailable, match="RPATH"):
        load(built["rpath"], (manifest_for(built["rpath"]),))


def test_device_artifacts_need_a_matching_measured_sm(built):
    device = manifest_for(built["ok"], memory_space="device")
    with pytest.raises(NativeUnavailable, match="needs a measured GPU compute capability"):
        load(built["ok"], (device,))
    for capability in ((8, 6), (9, 0), (10, 0)):
        with pytest.raises(NativeUnavailable, match="not in the artifact's targets"):
            load(built["ok"], (device,), device_capability=capability)
    assert load(built["ok"], (device,), device_capability=(12, 0)).manifest.memory_space == "device"


def test_path_rules(built, tmp_path):
    manifest = manifest_for(built["ok"])
    with pytest.raises(NativeUnavailable, match="absolute"):
        load("libok.so", (manifest,))
    with pytest.raises(FileNotFoundError):
        load(tmp_path / "missing.so", (manifest,))
    link = tmp_path / "link.so"; link.symlink_to(built["ok"])
    with pytest.raises(NativeUnavailable, match="regular file"):
        load(link, (manifest,))
    writable = tmp_path / "w.so"; shutil.copy(built["ok"], writable); writable.chmod(0o775)
    with pytest.raises(NativeUnavailable, match="writable"):
        load(writable, (manifest,))
    with pytest.raises(NativeUnavailable, match="regular file"):
        load(tmp_path, (manifest,))


def test_one_provider_per_process_and_reload_is_idempotent(built, tmp_path):
    manifest = manifest_for(built["ok"])
    first = load(built["ok"], (manifest,))
    assert load(built["ok"], (manifest,)) is first
    other = tmp_path / "other.so"; other.write_bytes(built["ok"].read_bytes() + b"\0"); other.chmod(0o755)
    other_manifest = manifest_for(other)
    with pytest.raises(NativeUnavailable, match="different build of this provider"):
        load(other, (other_manifest,))
    renamed = manifest_for(other, name="second-provider")
    with pytest.raises(NativeUnavailable, match="another native provider"):
        load(other, (renamed,))


def test_loaded_bytes_are_the_verified_bytes_even_if_the_file_is_removed(built, tmp_path):
    copy = tmp_path / "copy.so"; shutil.copy(built["ok"], copy); copy.chmod(0o755)
    library = load(copy, (manifest_for(copy),))
    copy.unlink()
    out = ops.row_fingerprint(library, [ops.ColumnData(np.array([1, 1], dtype=np.int64))], ops.HostMemory())
    assert out[0] == out[1]


def test_invalid_inputs_are_rejected(built):
    library = load(built["ok"], (manifest_for(built["ok"]),)); memory = ops.HostMemory()
    with pytest.raises(ExecutionError):
        ops.row_fingerprint(library, [], memory)
    with pytest.raises(ExecutionError):
        ops.row_fingerprint(library, [ops.ColumnData(np.zeros(3, dtype=np.int64)), ops.ColumnData(np.zeros(2, dtype=np.int64))], memory)
    with pytest.raises(ExecutionError, match="not int8"):
        ops.row_fingerprint(library, [ops.ColumnData(np.zeros(3, dtype=np.int8))], memory)
    with pytest.raises(ops.NativeError):
        ops.numeric_scan(library, ops.ColumnData(np.zeros(3)), 5.0, 1.0, memory)       # minimum > maximum: the library refuses
    assert ops.row_fingerprint(library, [ops.ColumnData(np.zeros(0, dtype=np.int64))], memory).size == 0


def frame(values):
    return pl.DataFrame(values).with_columns(pl.Series(tabular.ROW_ID, list(range(len(next(iter(values.values())))))))


def test_dedupe_matches_the_cpu_implementation_including_nulls_nan_and_signed_zero(built):
    library = load(built["ok"], (manifest_for(built["ok"]),)); memory = ops.HostMemory()
    rng = np.random.default_rng(7)
    for trial in range(20):
        n = 200
        a = pl.Series(rng.integers(0, 6, n).tolist(), dtype=pl.Int64).to_list()
        b = rng.choice([0.0, -0.0, math.nan, 1.5, math.inf], n).tolist()
        data = {"a": [None if rng.random() < .1 else v for v in a], "b": [None if rng.random() < .1 else v for v in b]}
        f = frame(data)
        kept, dropped = ops.dedupe_exact(f, ["a", "b"], library, memory)
        want_kept, want_dropped = tabular.dedupe_exact(f, ["a", "b"])
        assert kept[tabular.ROW_ID].to_list() == want_kept[tabular.ROW_ID].to_list(), trial
        assert dropped[tabular.ROW_ID].to_list() == want_dropped[tabular.ROW_ID].to_list(), trial


def test_a_fingerprint_collision_never_drops_a_distinct_row(built, monkeypatch):
    library = load(built["ok"], (manifest_for(built["ok"]),))
    monkeypatch.setattr(ops, "row_fingerprint", lambda lib, cols, mem: np.zeros(len(cols[0].values), dtype=np.uint64))   # everything collides
    f = frame({"a": [1, 2, 1, 3, 2]})
    kept, dropped = ops.dedupe_exact(f, ["a"], library, ops.HostMemory())
    assert kept["a"].to_list() == [1, 2, 3] and dropped["a"].to_list() == [1, 2]


def test_unsupported_columns_fail_loudly_with_no_silent_fallback(built):
    library = load(built["ok"], (manifest_for(built["ok"]),))
    with pytest.raises(ExecutionError, match="numeric columns only"):
        ops.dedupe_exact(frame({"s": ["x", "y"]}), ["s"], library, ops.HostMemory())


def _selector(preference="gpu", fallback=False):
    from atalla.engines.selection import Selector

    return Selector(preference, fallback)


def test_dispatch_is_off_unless_the_env_var_is_set(monkeypatch):
    monkeypatch.delenv("ATALLA_NATIVE_LIBRARY", raising=False)
    assert _selector("cpu").choose("dedupe_exact", 10)[0] == "polars-cpu"


def test_dispatch_fails_closed_without_an_approved_artifact(monkeypatch, built):
    monkeypatch.setenv("ATALLA_NATIVE_LIBRARY", str(built["ok"]))
    from atalla.exceptions import EngineUnavailableError

    with pytest.raises(EngineUnavailableError, match="no native artifact is approved"):
        _selector().choose("dedupe_exact", 10)
    backend, reason = _selector(fallback=True).choose("dedupe_exact", 10)   # only an explicit allow_cpu_fallback reaches the CPU, and says why
    assert backend == "polars-cpu" and "no native artifact is approved" in reason


def test_dispatch_runs_the_exact_verified_binary_end_to_end(monkeypatch, built, tmp_path):
    from atalla.core.executor import execute
    from conftest import spec_for

    manifest = manifest_for(built["ok"])
    monkeypatch.setattr(loader, "APPROVED", (manifest,))
    monkeypatch.setenv("ATALLA_NATIVE_LIBRARY", str(built["ok"]))
    selector = _selector()
    assert selector.choose("dedupe_exact", 10) == ("native-sm120-gpu", None)
    assert _selector(fallback=True).choose("filter", 10)[0] == "polars-cpu"             # only the supported op is routed to the native backend
    (tmp_path / "n.csv").write_text("a,b\n1,2.5\n1,2.5\n2,\n2,\n3,4.0\n")
    spec = spec_for(("d", "dedupe_exact", {}), path="n.csv", engine={"preference": "gpu", "allow_cpu_fallback": True})
    result = execute(spec, tmp_path)
    step = next(s for s in result["history"] if s["node_id"] == "d")
    assert step["backend"] == "native-sm120-gpu" and step["rows_out"] == 3 and step["rejected"] == 2
    assert step["native"]["sha256"] == manifest.sha256 and step["native"]["memory_space"] == "host"   # the evidence names the exact binary


def test_manifest_candidate_is_derived_from_the_bytes_and_refuses_rpath(built):
    from atalla.native import from_library

    m = from_library(built["ok"], name="atalla-host-ref", abi=1, source_commit=COMMIT, memory_space="host")
    assert m.sha256 == hashlib.sha256(built["ok"].read_bytes()).hexdigest() and set(loader.REQUIRED_SYMBOLS) == set(m.symbols)
    assert load(built["ok"], (m,)).manifest == m                      # a derived candidate loads the very bytes it came from
    with pytest.raises(ValueError, match="RPATH"):
        from_library(built["rpath"], name="x", abi=1, source_commit=COMMIT, memory_space="host")
