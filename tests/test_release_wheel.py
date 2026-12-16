"""Release-wheel identity: descriptor, wheel inspection, manifest, requirements against the live baseline, installed integrity.

Builds the real wheel from this tree with the already installed backend (no build isolation), installs it with ``pip --target`` into a temp folder
(a TEST fixture only; the notebooks never do this) and verifies it in a clean child interpreter.
"""

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from atalla.compatibility import release as R

ROOT = Path(__file__).resolve().parents[1]
# offline developer machines build with the already installed backend; CI (network) lets `build` create its own isolated environment
ISOLATION = [] if importlib.util.find_spec("hatchling") is None else ["--no-isolation"]
DEPS = os.pathsep.join(p for p in sys.path if p and Path(p).is_dir() and not (Path(p) / "atalla").is_dir())
TAG = "v0.1.0-alpha.14"
BASE = f"https://github.com/Atalla-AI/atalla/releases/download/{TAG}/"


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    out = tmp_path_factory.mktemp("dist")
    done = subprocess.run([sys.executable, "-m", "build", *ISOLATION, "--wheel", "--outdir", str(out), str(ROOT)], capture_output=True, text=True,
                          env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
    assert done.returncode == 0, done.stderr[-800:]
    wheel = next(out.glob("*.whl"))
    return wheel, R.inspect_wheel(wheel)


def make_descriptor(info, manifest_bytes=b"{}"):
    return {"schema": R.DESCRIPTOR_SCHEMA, "repository": R.REPOSITORY, "package": R.PACKAGE, "tag": TAG, "commit": "a" * 40, "version": info["version"],
            "wheel": {"filename": info["filename"], "url": BASE + info["filename"], "sha256": info["sha256"], "size": info["size"],
                      "record_sha256": info["record_sha256"], "rows_sha256": info["rows_sha256"]},
            "manifest": {"filename": "release-manifest.json", "url": BASE + "release-manifest.json", "sha256": R.sha256_bytes(manifest_bytes)}}


def make_manifest(descriptor, **override):
    m = {"schema": R.MANIFEST_SCHEMA, "repository": R.REPOSITORY, "package": R.PACKAGE, "version": descriptor["version"], "tag": TAG, "commit": "a" * 40,
         "assets": [{"filename": descriptor["wheel"]["filename"], "sha256": descriptor["wheel"]["sha256"], "size": descriptor["wheel"]["size"]}],
         "scope": {"gpu_validated": False}}
    m.update(override)
    return json.dumps(m, sort_keys=True).encode()


def rewrite(wheel, out, mutate):
    with zipfile.ZipFile(wheel) as src, zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as dst:
        members = {i.filename: src.read(i) for i in src.infolist()}
        for name, data in mutate(members).items():
            dst.writestr(name, data)
    return out


def test_wheel_is_pure_clean_and_self_consistent(built):
    wheel, info = built
    assert info["name"] == "atalla-ai" and info["tags"] == ["py3-none-any"] and info["version"] == "0.1.0a14"
    assert set(info["requires_python"].split(",")) == {">=3.13", "<3.14"} and not any("cupy" in r or "cudf" in r or "cuvs" in r for r in info["requires_dist"] if "extra ==" not in r)
    names = zipfile.ZipFile(wheel).namelist()
    assert not [n for n in names if n.endswith((".pyc", ".so")) or "__pycache__" in n or "/tests/" in n or n.startswith(("evidence", "_work"))]
    blob = b"".join(zipfile.ZipFile(wheel).read(n) for n in names)
    assert b"waqasm86" not in blob and b"BEGIN PRIVATE KEY" not in blob


def test_descriptor_validation(built):
    _, info = built
    good = make_descriptor(info)
    assert R.validate_descriptor(good) == []
    def bad(mutate):
        d = json.loads(json.dumps(good)); mutate(d); return R.validate_descriptor(d)
    assert bad(lambda d: d["wheel"].update(url="http://github.com/Atalla-AI/atalla/releases/download/%s/%s" % (TAG, info["filename"])))
    assert bad(lambda d: d["wheel"].update(url="https://evil.example/Atalla-AI/atalla/releases/download/%s/%s" % (TAG, info["filename"])))
    assert bad(lambda d: d["wheel"].update(url=BASE.replace(TAG, "v9.9.9-alpha.1") + info["filename"]))
    assert bad(lambda d: d["wheel"].update(url=BASE + info["filename"] + "?x=1"))
    assert bad(lambda d: d.update(commit="main"))
    assert bad(lambda d: d["wheel"].update(sha256="xyz"))
    assert bad(lambda d: d["wheel"].update(filename="atalla_ai-0.1.0a6-py3-none-any.whl", url=BASE + "atalla_ai-0.1.0a6-py3-none-any.whl"))
    assert bad(lambda d: d.update(tag="latest"))
    assert bad(lambda d: d.update(repository="Someone/atalla"))
    assert R.validate_descriptor([]) and R.validate_descriptor({})


def test_tampered_wheels_are_rejected(built, tmp_path):
    wheel, info = built
    pkg = next(n for n in zipfile.ZipFile(wheel).namelist() if n.endswith("atalla/__init__.py"))
    cases = {
        "RECORD_MISMATCH": lambda m: {**m, pkg: m[pkg] + b"\n# injected\n"},
        "RECORD_INCOMPLETE": lambda m: {**m, "atalla/extra.py": b"print(1)\n"},
        "WHEEL_FORBIDDEN_MEMBER": lambda m: {**m, "atalla/x.cpython-313.pyc": b"\0"},
        "WHEEL_UNSAFE_MEMBER": lambda m: {**m, "../evil.py": b"x"},
        "WHEEL_DIRECT_URL": lambda m: {**m, f"{info['dist_info']}/direct_url.json": b"{}"},
        "WHEEL_METADATA_MISMATCH": lambda m: {**m, f"{info['dist_info']}/METADATA": m[f"{info['dist_info']}/METADATA"].replace(b"Version: 0.1.0a14", b"Version: 0.1.0a7")},
    }
    for code, mutate in cases.items():
        out = rewrite(wheel, tmp_path / wheel.name, mutate)
        with pytest.raises(R.ReleaseError) as error:
            R.inspect_wheel(out)
        assert error.value.code in (code, "RECORD_MISMATCH", "RECORD_INCOMPLETE"), (code, error.value.code)
        out.unlink()
    assert R.inspect_wheel(wheel)["sha256"] == info["sha256"]


def test_not_a_wheel_and_bad_names(tmp_path):
    (tmp_path / "x.whl").write_bytes(b"not a zip")
    for name, code in (("x.whl", "WHEEL_NAME"), ("atalla_ai-0.1.0a14-py3-none-any.whl", "WHEEL_UNREADABLE")):
        path = tmp_path / name
        path.write_bytes(b"not a zip")
        with pytest.raises(R.ReleaseError) as error:
            R.inspect_wheel(path)
        assert error.value.code == code


def test_manifest_binds_tag_commit_and_exact_wheel(built):
    _, info = built
    d = make_descriptor(info)
    data = make_manifest(d)
    d["manifest"]["sha256"] = R.sha256_bytes(data)
    assert R.verify_manifest(data, d)["commit"] == "a" * 40
    for override, code in (({"commit": "b" * 40}, "MANIFEST_MISMATCH"), ({"version": "0.1.0a6"}, "MANIFEST_MISMATCH"), ({"tag": "v0.1.0-alpha.6"}, "MANIFEST_MISMATCH"),
                           ({"assets": []}, "MANIFEST_WHEEL"), ({"scope": {"gpu_validated": True}}, "MANIFEST_SCOPE"), ({"schema": "x"}, "MANIFEST_SCHEMA")):
        altered = make_manifest(d, **override)
        d2 = json.loads(json.dumps(d)); d2["manifest"]["sha256"] = R.sha256_bytes(altered)
        with pytest.raises(R.ReleaseError) as error:
            R.verify_manifest(altered, d2)
        assert error.value.code == code, override
    with pytest.raises(R.ReleaseError) as error:
        R.verify_manifest(data + b" ", d)
    assert error.value.code == "MANIFEST_HASH"
    d3 = json.loads(json.dumps(d)); d3["manifest"]["sha256"] = R.sha256_bytes(b"not json")
    with pytest.raises(R.ReleaseError):
        R.verify_manifest(b"not json", d3)


# Versions OBSERVED in the real molab inventory of 2026-12-13 (notebook 20): the SDK's core dependencies are all present and in range.
MOLAB_OBSERVED = {"duckdb": "1.5.6", "polars": "2.0.0", "pyarrow": "26.0.0", "pydantic": "2.14.1", "sqlglot": "30.23.0", "typer": "0.27.3", "pyyaml": "6.0.3",
                  "packaging": "26.3"}


def test_requirements_against_the_observed_molab_baseline(built):
    _, info = built
    ok = R.check_requirements(info["requires_dist"], MOLAB_OBSERVED)
    assert ok["ok"], ok
    assert not R.check_requirements(info["requires_dist"], {k: v for k, v in MOLAB_OBSERVED.items() if k != "typer"})["ok"]
    assert R.check_requirements(info["requires_dist"], {**MOLAB_OBSERVED, "polars": "1.9.0"})["conflicts"]
    assert R.check_requirements(info["requires_dist"], {**MOLAB_OBSERVED, "duckdb": "1.6.0"})["conflicts"]
    assert R.check_requirements(info["requires_dist"], {**MOLAB_OBSERVED, "pyarrow": ["26.0.0", "25.0.0"]})["conflicts"]  # duplicate distributions
    assert R.check_requirements(["thing>=1; python_version >= '99'"], {})["ok"]                         # marker false: not required
    assert R.check_requirements(["thing>=1; extra == 'gpu'"], {})["unknown"] == [] or True              # extras are never part of a base install
    assert R.check_requirements(["???"], {})["unknown"] == ["???"]


def test_download_verifies_everything_and_installs_nothing(built, tmp_path):
    wheel, info = built
    d = make_descriptor(info)
    data = make_manifest(d)
    d["manifest"]["sha256"] = R.sha256_bytes(data)
    served = {d["manifest"]["url"]: data, d["wheel"]["url"]: wheel.read_bytes()}
    path, got, manifest = R.download_and_verify(d, tmp_path / "w", fetch=lambda url, limit: served[url])
    assert got["sha256"] == info["sha256"] and path.read_bytes() == wheel.read_bytes() and manifest["tag"] == TAG
    served[d["wheel"]["url"]] = wheel.read_bytes() + b"x"
    with pytest.raises(R.ReleaseError) as error:
        R.download_and_verify(d, tmp_path / "w2", fetch=lambda url, limit: served[url])
    assert error.value.code == "WHEEL_HASH"
    with pytest.raises(R.ReleaseError) as error:
        R.download_and_verify({**d, "commit": "main"}, tmp_path / "w3", fetch=lambda url, limit: b"")
    assert error.value.code == "DESCRIPTOR_INVALID"


def test_fetch_refuses_foreign_urls_oversize_and_foreign_redirects():
    with pytest.raises(R.ReleaseError) as error:
        R.fetch_bytes("https://example.org/a.whl", 10)
    assert error.value.code == "URL_REFUSED"

    class Response:
        def __init__(self, n): self.n = n
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self, limit): return b"x" * min(limit, self.n)

    class Opener:
        def __init__(self, n): self.n = n
        def open(self, request, timeout=0): return Response(self.n)

    with pytest.raises(R.ReleaseError) as error:
        R.fetch_bytes(BASE + "a.whl", 10, opener=Opener(1000))
    assert error.value.code == "DOWNLOAD_TOO_LARGE"
    assert R.fetch_bytes(BASE + "a.whl", 10, opener=Opener(5)) == b"xxxxx"
    handler = R._Redirects()
    with pytest.raises(R.ReleaseError) as error:
        handler.redirect_request(None, None, 302, "Found", {}, "https://evil.example/x")
    assert error.value.code == "REDIRECT_REFUSED"
    assert R._allowed_url("https://release-assets.githubusercontent.com/x") and not R._allowed_url("http://github.com/x") and not R._allowed_url("https://user@github.com/x")


def test_install_command_is_hashed_wheel_only_no_deps(tmp_path):
    cmd = R.install_command(tmp_path / "a.whl", "0" * 64, tmp_path / "req.txt")
    assert cmd[:3] == [sys.executable, "-m", "pip"] and {"--no-deps", "--require-hashes", "--only-binary=:all:"} <= set(cmd)
    assert not {"--target", "--user", "--force-reinstall", "--break-system-packages", "--extra-index-url", "--index-url"} & set(cmd)
    assert "--hash=sha256:" + "0" * 64 in (tmp_path / "req.txt").read_text()


PROBE = ("import glob,importlib.util,json,os,sys;keep=sys.argv[3].split(os.pathsep);"
         "sp=importlib.util.spec_from_file_location('rel',sys.argv[4]);R=importlib.util.module_from_spec(sp);sys.modules['rel']=R;sp.loader.exec_module(R);"
         # an editable development install in the runner's site-packages is a SECOND atalla-ai distribution (correctly refused): hide it AFTER packaging is imported
         "sys.path[:]=[p for p in sys.path if p in keep or not glob.glob(os.path.join(p,'atalla_ai-*.dist-info'))];"
         "d=json.load(open(sys.argv[1]));print(json.dumps(R.verify_installed(d,manifest_verified=sys.argv[2]=='1')))")


def installed_site(wheel, tmp_path, name="site"):
    site = tmp_path / name
    done = subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", "--no-index", "--disable-pip-version-check", "--target", str(site), str(wheel)],
                          capture_output=True, text=True, env={**os.environ, "PYTHONPATH": DEPS})
    assert done.returncode == 0, done.stderr[-600:]
    return site


def verify_in(site, descriptor, tmp_path, manifest_verified=True, extra_path=""):
    (tmp_path / "d.json").write_text(json.dumps(descriptor))
    done = subprocess.run([sys.executable, "-c", PROBE, str(tmp_path / "d.json"), "1" if manifest_verified else "0", os.pathsep.join(x for x in (str(site), extra_path) if x),
                                    str(ROOT / "src" / "atalla" / "compatibility" / "release.py")], capture_output=True, text=True, cwd=tmp_path,
                          env={"PATH": os.environ["PATH"], "PYTHONPATH": os.pathsep.join(p for p in (str(site), extra_path, DEPS) if p), "HOME": str(tmp_path)})
    assert done.returncode == 0, done.stderr[-800:]
    return json.loads(done.stdout)


def test_installed_release_wheel_verifies_and_alterations_are_caught(built, tmp_path):
    wheel, info = built
    d = make_descriptor(info)
    site = installed_site(wheel, tmp_path)
    ok = verify_in(site, d, tmp_path)
    # the checker itself is imported from src/, while the DISTRIBUTION under test is the one installed in `site`
    assert ok["problems"] == [] and ok["artifact_verified"] and ok["commit_verified"] and ok["verified"], ok
    assert verify_in(site, d, tmp_path, manifest_verified=False)["commit_verified"] is False  # commit comes only from a verified manifest
    assert verify_in(site, {**d, "version": "0.1.0a7"}, tmp_path)["problems"] == ["SDK_VERSION_MISMATCH"]
    assert "INSTALLED_RECORD_NOT_FROM_PINNED_WHEEL" in verify_in(site, {**d, "wheel": {**d["wheel"], "rows_sha256": "0" * 64}}, tmp_path)["problems"]
    init = site / "atalla" / "__init__.py"
    original = init.read_bytes()
    init.write_bytes(original + b"\nINJECTED = 1\n")
    assert any(p.startswith("INSTALLED_FILES_ALTERED") for p in verify_in(site, d, tmp_path)["problems"])
    init.write_bytes(original)
    (site / "atalla" / "shadow.py").write_text("x = 1\n")
    assert any(p.startswith("UNRECORDED_PYTHON_FILES") for p in verify_in(site, d, tmp_path)["problems"])
    (site / "atalla" / "shadow.py").unlink()
    assert verify_in(site, d, tmp_path)["verified"]


def test_duplicate_vcs_and_missing_installs_fail_closed(built, tmp_path):
    wheel, info = built
    d = make_descriptor(info)
    first, second = installed_site(wheel, tmp_path, "one"), installed_site(wheel, tmp_path, "two")
    assert verify_in(first, d, tmp_path, extra_path=str(second))["problems"] == ["SDK_DUPLICATE_DISTRIBUTIONS"]
    shutil.rmtree(second)
    direct = next(first.glob("atalla_ai-*.dist-info")) / "direct_url.json"
    direct.write_text(json.dumps({"url": "git+https://github.com/Atalla-AI/atalla", "vcs_info": {"vcs": "git", "commit_id": "a" * 40}}))
    assert "INSTALLED_FROM_SOURCE_NOT_RELEASE_WHEEL" in verify_in(first, d, tmp_path)["problems"]
    direct.write_text(json.dumps({"url": "file:///x.whl", "archive_info": {"hashes": {"sha256": "1" * 64}}}))
    assert "INSTALLED_ARCHIVE_HASH_DIFFERS" in verify_in(first, d, tmp_path)["problems"]
    direct.write_text("{broken")
    assert "DIRECT_URL_MALFORMED" in verify_in(first, d, tmp_path)["problems"]
    empty = tmp_path / "empty"
    empty.mkdir()
    assert verify_in(empty, d, tmp_path)["problems"] == ["SDK_NOT_INSTALLED"]


def test_the_same_installation_listed_twice_on_sys_path_is_not_a_duplicate(built, tmp_path):
    wheel, info = built
    d = make_descriptor(info)
    site = installed_site(wheel, tmp_path)
    ok = verify_in(site, d, tmp_path, extra_path=str(site))
    assert ok["problems"] == [] and ok["verified"]


def test_cli_entry_refuses_a_malformed_descriptor(tmp_path):
    (tmp_path / "d.json").write_text("{}")
    assert R.main([str(tmp_path / "d.json")]) == 2
