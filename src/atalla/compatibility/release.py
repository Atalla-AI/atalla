"""Release-wheel identity for the GitHub-only alpha distribution.

Standard library + ``packaging`` only, and it never imports ``atalla`` itself, so the SAME file runs as the pre-import bootstrap in a notebook
(the notebook generator inlines it byte for byte) and as ``atalla env verify-release`` after installation.

What is verified, and what is not:

* A *descriptor* is pinned outside the release (in the notebook candidate): tag, commit, version, wheel URL/size/sha256, wheel ``RECORD`` sha256 and the
  sha256 of ``release-manifest.json``. Nothing the wheel says about itself is trusted.
* The release manifest is checked against the descriptor (and so is the wheel). That binds tag -> commit -> wheel bytes ONLY through the pinned
  descriptor; it is not a signature. A GitHub build attestation is a separate, independent check (``gh attestation verify``) that this module does
  not claim to perform.
* After installation the installed files are compared with the wheel's ``RECORD`` and the ``RECORD`` digest with the descriptor.
  ``direct_url.json`` of a URL install carries ``archive_info`` (never ``vcs_info``); it is read, never fabricated.
"""

from __future__ import annotations

import base64
import hashlib
import importlib.metadata
import importlib.util
import json
import re
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

from packaging.markers import InvalidMarker, UndefinedComparison, UndefinedEnvironmentName
from packaging.requirements import InvalidRequirement, Requirement
from packaging.utils import canonicalize_name, parse_wheel_filename
from packaging.version import InvalidVersion, Version

DESCRIPTOR_SCHEMA = "atalla.release-descriptor/1"
MANIFEST_SCHEMA = "atalla.release-manifest/1"
PROVENANCE_SCHEMA = "atalla.release-provenance/1"
REPOSITORY = "Atalla-AI/atalla"
PACKAGE = "atalla-ai"
SHA256 = re.compile(r"^[0-9a-f]{64}$")
COMMIT = re.compile(r"^[0-9a-f]{40}$")
TAG = re.compile(r"^v\d+\.\d+\.\d+-(alpha|beta|rc)\.\d+$")
DOWNLOAD_HOSTS = ("github.com", "objects.githubusercontent.com", "release-assets.githubusercontent.com")
MAX_WHEEL_BYTES = 20_000_000
MAX_MANIFEST_BYTES = 1_000_000
MAX_UNPACKED_BYTES = 80_000_000
MAX_MEMBERS = 5000


class ReleaseError(Exception):
    """A release check failed; ``code`` is stable and safe to show."""

    def __init__(self, code: str, message: str):
        super().__init__(f"{code}: {message}")
        self.code, self.message = code, message


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


# --- descriptor -----------------------------------------------------------------------------------------------------------------------
def validate_descriptor(descriptor) -> list[str]:
    """Structural problems of a pinned release descriptor (empty list means well formed; it does not mean authentic)."""
    if not isinstance(descriptor, dict):
        return ["descriptor is not an object"]
    problems = []
    if descriptor.get("schema") != DESCRIPTOR_SCHEMA:
        problems.append("schema")
    if descriptor.get("repository") != REPOSITORY:
        problems.append("repository")
    if descriptor.get("package") != PACKAGE:
        problems.append("package")
    tag = descriptor.get("tag")
    if not isinstance(tag, str) or not TAG.match(tag):
        problems.append("tag")
    if not isinstance(descriptor.get("commit"), str) or not COMMIT.match(descriptor["commit"]):
        problems.append("commit must be a full 40-hex SHA")
    try:
        Version(str(descriptor.get("version")))
    except InvalidVersion:
        problems.append("version")
    wheel, manifest = descriptor.get("wheel"), descriptor.get("manifest")
    if not isinstance(wheel, dict) or not isinstance(manifest, dict):
        return problems + ["wheel/manifest blocks"]
    for label, block in (("wheel", wheel), ("manifest", manifest)):
        if not isinstance(block.get("sha256"), str) or not SHA256.match(block["sha256"]):
            problems.append(f"{label}.sha256")
        url = block.get("url")
        if not isinstance(url, str) or not _allowed_url(url, first=True):
            problems.append(f"{label}.url must be an https GitHub release asset URL")
        elif isinstance(tag, str) and f"/releases/download/{tag}/" not in url:
            problems.append(f"{label}.url does not belong to the pinned tag")
        if not isinstance(block.get("filename"), str) or "/" in block["filename"] or not block["filename"]:
            problems.append(f"{label}.filename")
        elif isinstance(url, str) and not url.endswith("/" + block["filename"]):
            problems.append(f"{label}.url does not end with its filename")
    if not isinstance(wheel.get("size"), int) or not 0 < wheel["size"] <= MAX_WHEEL_BYTES:
        problems.append("wheel.size")
    for key in ("record_sha256", "rows_sha256"):
        if not isinstance(wheel.get(key), str) or not SHA256.match(wheel[key]):
            problems.append(f"wheel.{key}")
    if isinstance(wheel.get("filename"), str):
        try:
            name, version, _, tags = parse_wheel_filename(wheel["filename"])
            if canonicalize_name(name) != PACKAGE or str(version) != str(descriptor.get("version")):
                problems.append("wheel filename does not match package/version")
            if {str(t) for t in tags} != {"py3-none-any"}:
                problems.append("wheel must be py3-none-any")
        except Exception:  # noqa: BLE001 - any parse failure is a rejection
            problems.append("wheel filename")
    return problems


def _allowed_url(url: str, first: bool = False) -> bool:
    parts = urllib.parse.urlsplit(url)
    if parts.scheme != "https" or parts.username or parts.password or parts.port not in (None, 443) or not parts.hostname:
        return False
    host = parts.hostname.lower()
    if first:
        return host == "github.com" and parts.path.startswith(f"/{REPOSITORY}/releases/download/") and not parts.query
    return host in DOWNLOAD_HOSTS or host.endswith(".githubusercontent.com")


class _Redirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not _allowed_url(newurl):
            raise ReleaseError("REDIRECT_REFUSED", "the download redirected to a host that is not an official GitHub release host")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def fetch_bytes(url: str, limit: int, opener=None, timeout: int = 60) -> bytes:
    """Bounded download from an official GitHub release URL; redirects stay on official hosts."""
    if not _allowed_url(url, first=True):
        raise ReleaseError("URL_REFUSED", "not an official GitHub release asset URL")
    opener = opener or urllib.request.build_opener(_Redirects)
    try:
        with opener.open(urllib.request.Request(url, headers={"User-Agent": "atalla-release-verifier"}), timeout=timeout) as response:
            data = response.read(limit + 1)
    except ReleaseError:
        raise
    except (urllib.error.URLError, OSError, TimeoutError) as error:
        raise ReleaseError("DOWNLOAD_FAILED", type(error).__name__) from None
    if len(data) > limit:
        raise ReleaseError("DOWNLOAD_TOO_LARGE", f"more than {limit} bytes")
    return data


# --- wheel ----------------------------------------------------------------------------------------------------------------------------
def _record_rows(text: str) -> dict:
    rows = {}
    for line in text.splitlines():
        if not line.strip():
            continue
        parts = line.rsplit(",", 2)
        if len(parts) != 3:
            raise ReleaseError("RECORD_MALFORMED", "a RECORD row does not have three fields")
        path, digest, size = parts
        if path in rows:
            raise ReleaseError("RECORD_MALFORMED", "duplicate RECORD path")
        rows[path] = (digest, size)
    return rows


INSTALLER_ROWS = ("INSTALLER", "REQUESTED", "direct_url.json", "RECORD")


def rows_digest(rows: dict, dist_info: str | None = None) -> str:
    """sha256 over the sorted ``path,digest,size`` rows of the wheel's OWN files.

    Installers rewrite RECORD (INSTALLER, REQUESTED, direct_url.json, generated scripts, byte-compiled caches), so the installed RECORD is compared through this digest
    of only the rows that came from the wheel: package files and the dist-info files METADATA, WHEEL, entry_points.txt, licences.
    """
    kept = []
    for path, (digest, size) in sorted(rows.items()):
        leaf = path.rsplit("/", 1)[-1]
        if not digest or "__pycache__/" in path or path.startswith("../") or path.startswith("/") or (leaf in INSTALLER_ROWS and "/" in path and path.split("/")[0].endswith(".dist-info")):
            continue
        kept.append(f"{path},{digest},{size}")
    return sha256_bytes("\n".join(kept).encode("utf-8"))


def _digest_ok(digest: str, data: bytes) -> bool:
    if not digest.startswith("sha256="):
        return False
    expected = digest[7:]
    return base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode() == expected


def _safe_member(name: str) -> bool:
    return bool(name) and not name.startswith("/") and "\\" not in name and ".." not in name.split("/") and ":" not in name.split("/")[0]


def inspect_wheel(path: Path) -> dict:
    """Open a wheel WITHOUT importing or installing anything. Raises ReleaseError on any structural problem."""
    path = Path(path)
    try:
        name, version, _, tags = parse_wheel_filename(path.name)
    except Exception:  # noqa: BLE001
        raise ReleaseError("WHEEL_NAME", "not a valid wheel filename") from None
    try:
        archive = zipfile.ZipFile(path)
    except (zipfile.BadZipFile, OSError):
        raise ReleaseError("WHEEL_UNREADABLE", "not a readable zip archive") from None
    with archive:
        infos = archive.infolist()
        if len(infos) > MAX_MEMBERS or sum(i.file_size for i in infos) > MAX_UNPACKED_BYTES:
            raise ReleaseError("WHEEL_TOO_LARGE", "member count or unpacked size is over the limit")
        names = [i.filename for i in infos]
        if len(set(names)) != len(names):
            raise ReleaseError("WHEEL_DUPLICATE_MEMBER", "the archive repeats a member name")
        if not all(_safe_member(n) for n in names):
            raise ReleaseError("WHEEL_UNSAFE_MEMBER", "an absolute path, backslash or '..' member")
        if any(n.endswith((".pyc", ".pyo", ".so", ".dll", ".dylib")) or "__pycache__" in n for n in names):
            raise ReleaseError("WHEEL_FORBIDDEN_MEMBER", "bytecode or a compiled binary inside a pure Python wheel")
        dist_infos = sorted({n.split("/")[0] for n in names if n.split("/")[0].endswith(".dist-info")})
        if len(dist_infos) != 1:
            raise ReleaseError("WHEEL_DIST_INFO", "exactly one .dist-info directory is required")
        info = dist_infos[0]
        if f"{info}/direct_url.json" in names:
            raise ReleaseError("WHEEL_DIRECT_URL", "a wheel must not ship direct_url.json")
        try:
            metadata_text = archive.read(f"{info}/METADATA").decode("utf-8")
            wheel_text = archive.read(f"{info}/WHEEL").decode("utf-8")
            record_bytes = archive.read(f"{info}/RECORD")
        except KeyError:
            raise ReleaseError("WHEEL_METADATA_MISSING", "METADATA, WHEEL or RECORD is missing") from None
        headers = _headers(metadata_text)
        if canonicalize_name(headers.get("Name", [""])[0]) != canonicalize_name(name) or headers.get("Version", [""])[0] != str(version):
            raise ReleaseError("WHEEL_METADATA_MISMATCH", "METADATA name/version differs from the filename")
        wheel_headers = _headers(wheel_text)
        if wheel_headers.get("Root-Is-Purelib", [""])[0].lower() != "true" or set(wheel_headers.get("Tag", [])) != {"py3-none-any"}:
            raise ReleaseError("WHEEL_TAG", "WHEEL does not declare a pure py3-none-any wheel")
        rows = _record_rows(record_bytes.decode("utf-8"))
        record_name = f"{info}/RECORD"
        for member in names:
            if member.endswith("/") or member == record_name:
                continue
            if member not in rows:
                raise ReleaseError("RECORD_INCOMPLETE", "a file in the wheel is not listed in RECORD")
            digest, size = rows[member]
            data = archive.read(member)
            if not _digest_ok(digest, data) or (size and int(size) != len(data)):
                raise ReleaseError("RECORD_MISMATCH", "a file's bytes differ from its RECORD hash")
        for listed in rows:
            if listed != record_name and listed not in names:
                raise ReleaseError("RECORD_EXTRA", "RECORD lists a file that is not in the wheel")
        if rows.get(record_name, ("", ""))[0] not in ("", None):
            raise ReleaseError("RECORD_SELF_HASH", "RECORD must not hash itself")
    return {"filename": path.name, "name": canonicalize_name(name), "version": str(version), "tags": sorted(str(t) for t in tags),
            "requires_python": headers.get("Requires-Python", [""])[0], "requires_dist": headers.get("Requires-Dist", []),
            "provides_extra": headers.get("Provides-Extra", []), "record_sha256": sha256_bytes(record_bytes), "rows_sha256": rows_digest(rows), "files": len(names),
            "sha256": sha256_path(path), "size": path.stat().st_size, "dist_info": info}


def _headers(text: str) -> dict:
    out: dict = {}
    for line in text.split("\n\n", 1)[0].splitlines():
        if line[:1] in (" ", "\t") or ":" not in line:
            continue
        key, value = line.split(":", 1)
        out.setdefault(key.strip(), []).append(value.strip())
    return out


def verify_wheel_against_descriptor(wheel: dict, descriptor: dict) -> list[str]:
    """Problems between an inspected wheel and the pinned descriptor (empty list: they agree)."""
    pinned = descriptor["wheel"]
    problems = []
    if wheel["sha256"] != pinned["sha256"]:
        problems.append("wheel sha256 differs from the pinned descriptor")
    if wheel["size"] != pinned["size"]:
        problems.append("wheel size differs from the pinned descriptor")
    if wheel["record_sha256"] != pinned["record_sha256"]:
        problems.append("wheel RECORD digest differs from the pinned descriptor")
    if wheel["rows_sha256"] != pinned["rows_sha256"]:
        problems.append("wheel file-row digest differs from the pinned descriptor")
    if wheel["version"] != descriptor["version"] or wheel["name"] != PACKAGE:
        problems.append("wheel name/version differs from the pinned descriptor")
    if wheel["filename"] != pinned["filename"]:
        problems.append("wheel filename differs from the pinned descriptor")
    return problems


def verify_manifest(data: bytes, descriptor: dict) -> dict:
    """The release manifest must hash to the pinned value and repeat the same tag, commit, version and wheel bytes."""
    pinned = descriptor["manifest"]
    if sha256_bytes(data) != pinned["sha256"]:
        raise ReleaseError("MANIFEST_HASH", "release-manifest.json does not match the pinned sha256")
    try:
        manifest = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        raise ReleaseError("MANIFEST_MALFORMED", "not JSON") from None
    if not isinstance(manifest, dict) or manifest.get("schema") != MANIFEST_SCHEMA:
        raise ReleaseError("MANIFEST_SCHEMA", "unexpected schema")
    for key in ("repository", "package", "version", "tag", "commit"):
        if manifest.get(key) != descriptor.get(key):
            raise ReleaseError("MANIFEST_MISMATCH", f"{key} differs from the pinned descriptor")
    assets = {a.get("filename"): a for a in manifest.get("assets", []) if isinstance(a, dict)}
    asset = assets.get(descriptor["wheel"]["filename"])
    if not asset or asset.get("sha256") != descriptor["wheel"]["sha256"] or asset.get("size") != descriptor["wheel"]["size"]:
        raise ReleaseError("MANIFEST_WHEEL", "the manifest does not list this exact wheel")
    if manifest.get("scope", {}).get("gpu_validated") is not False:
        raise ReleaseError("MANIFEST_SCOPE", "the manifest must state gpu_validated false")
    return manifest


# --- live environment -----------------------------------------------------------------------------------------------------------------
def _unique_distributions() -> list:
    """Every distribution on sys.path, each distinct dist-info folder once (a path listed twice on sys.path is the same installation)."""
    seen, unique = set(), []
    for dist in importlib.metadata.distributions():
        location = getattr(dist, "_path", None)
        key = str(Path(location).resolve()) if location is not None else None
        if key is not None and key in seen:
            continue
        if key is not None:
            seen.add(key)
        unique.append(dist)
    return unique


def installed_versions() -> dict:
    """name -> version of every distribution visible to THIS interpreter; duplicates are reported, never silently merged."""
    seen: dict = {}
    for dist in _unique_distributions():
        name = dist.metadata["Name"]
        if name:
            seen.setdefault(canonicalize_name(name), []).append(dist.version)
    return seen


def check_requirements(requires_dist: list, installed: dict, environment: dict | None = None) -> dict:
    """Requirements of the wheel (no extras) against what is already installed. Nothing is resolved or installed.

    ``installed`` maps names to a version or a list of versions. Markers use ``environment`` (default: this interpreter, which is what a
    notebook runs in); a marker that cannot be evaluated counts as unknown, never as satisfied.
    """
    missing, conflicts, unknown, satisfied = [], [], [], []
    for text in requires_dist:
        try:
            requirement = Requirement(text)
        except InvalidRequirement:
            unknown.append(text)
            continue
        if requirement.marker is not None:
            try:
                if not requirement.marker.evaluate({**(environment or {}), "extra": ""}):
                    continue
            except (UndefinedEnvironmentName, UndefinedComparison, InvalidMarker, ValueError):
                unknown.append(text)
                continue
        versions = installed.get(canonicalize_name(requirement.name))
        versions = [versions] if isinstance(versions, str) else (versions or [])
        if not versions:
            missing.append(text)
        elif len(versions) > 1:
            conflicts.append(f"{requirement.name}: several versions are installed ({', '.join(sorted(versions))})")
        elif not requirement.specifier.contains(Version(versions[0]), prereleases=True):
            conflicts.append(f"{requirement.name}=={versions[0]} does not satisfy {requirement.specifier}")
        else:
            satisfied.append(f"{requirement.name}=={versions[0]}")
    return {"missing": missing, "conflicts": conflicts, "unknown": unknown, "satisfied": satisfied,
            "ok": not (missing or conflicts or unknown)}


# --- installed integrity --------------------------------------------------------------------------------------------------------------
def verify_installed(descriptor: dict, manifest_verified: bool = False, package: str = PACKAGE) -> dict:
    """Does THIS interpreter's installed ``atalla-ai`` equal the pinned release? Reads files; never imports the package.

    ``artifact_verified`` means: exactly one distribution, version matches, the installed RECORD equals the pinned RECORD digest and every installed
    file hashes to its RECORD entry. ``commit_verified`` is only ever true when the caller states that the manifest and wheel were independently
    verified against the pinned descriptor (the commit comes from the pinned mapping, never from the wheel).
    """
    result = {"mode": "release-wheel", "tag": descriptor.get("tag"), "pinned_commit": descriptor.get("commit"), "version": descriptor.get("version"),
              "verified": False, "artifact_verified": False, "commit_verified": False, "problems": []}
    problems = result["problems"]
    found = [d for d in _unique_distributions() if d.metadata["Name"] and canonicalize_name(d.metadata["Name"]) == canonicalize_name(package)]
    if not found:
        problems.append("SDK_NOT_INSTALLED")
        return result
    if len(found) > 1:
        problems.append("SDK_DUPLICATE_DISTRIBUTIONS")
        return result
    dist = found[0]
    result["installed_version"] = dist.version
    if dist.version != descriptor.get("version"):
        problems.append("SDK_VERSION_MISMATCH")
        return result
    record = dist.read_text("RECORD")
    if record is None:
        problems.append("RECORD_MISSING")
        return result
    try:
        rows = _record_rows(record)
    except ReleaseError as error:
        problems.append(error.code)
        return result
    if rows_digest(rows) != descriptor["wheel"]["rows_sha256"]:
        problems.append("INSTALLED_RECORD_NOT_FROM_PINNED_WHEEL")
        return result
    root = Path(dist.locate_file(""))
    bad = []
    for relative, (digest, size) in rows.items():
        if relative.endswith("/RECORD") or not digest or relative.startswith("../"):
            continue  # RECORD cannot hash itself; generated console scripts live outside the distribution root
        path = root / relative
        try:
            if not path.resolve().is_relative_to(root.resolve()) or not _digest_ok(digest, path.read_bytes()):
                bad.append(relative)
        except OSError:
            bad.append(relative)
    if bad:
        problems.append(f"INSTALLED_FILES_ALTERED:{len(bad)}")
        result["altered_examples"] = bad[:5]
    package_dir = root / "atalla"
    if package_dir.is_dir():
        extra = [str(p.relative_to(root)) for p in package_dir.rglob("*.py") if str(p.relative_to(root)) not in rows]
        if extra:
            problems.append(f"UNRECORDED_PYTHON_FILES:{len(extra)}")
            result["unrecorded_examples"] = extra[:5]
    direct = dist.read_text("direct_url.json")
    if direct:
        try:
            info = json.loads(direct)
        except ValueError:
            info = None
        if not isinstance(info, dict):
            problems.append("DIRECT_URL_MALFORMED")
        elif "vcs_info" in info or "dir_info" in info:
            problems.append("INSTALLED_FROM_SOURCE_NOT_RELEASE_WHEEL")
        else:
            archive = info.get("archive_info") or {}
            hashes = archive.get("hashes") or ({"sha256": archive["hash"].split("=", 1)[1]} if str(archive.get("hash", "")).startswith("sha256=") else {})
            if hashes.get("sha256") and hashes["sha256"] != descriptor["wheel"]["sha256"]:
                problems.append("INSTALLED_ARCHIVE_HASH_DIFFERS")
            result["archive_hash_recorded"] = bool(hashes.get("sha256"))
    spec = importlib.util.find_spec("atalla")
    if spec is None or not spec.origin or not Path(spec.origin).resolve().is_relative_to(root.resolve()):
        problems.append("IMPORT_ORIGIN_OUTSIDE_DISTRIBUTION")
    if not problems:
        result["artifact_verified"] = True
        result["commit_verified"] = bool(manifest_verified)
        result["verified"] = bool(manifest_verified)
    return result


def provenance_record(descriptor: dict, wheel: dict | None, manifest_verified: bool, installed: dict | None, requirements: dict | None,
                      install: dict | None = None) -> dict:
    """What the notebook knows and how it knows it. Written next to the evidence; never inserted into the installed package."""
    return {"schema": PROVENANCE_SCHEMA, "repository": descriptor.get("repository"), "tag": descriptor.get("tag"), "commit": descriptor.get("commit"),
            "version": descriptor.get("version"), "wheel": {k: descriptor["wheel"].get(k) for k in ("filename", "url", "sha256", "size", "record_sha256", "rows_sha256")},
            "manifest": {k: descriptor["manifest"].get(k) for k in ("filename", "url", "sha256")},
            "checks": {"wheel_matches_descriptor": wheel is not None, "manifest_matches_descriptor": bool(manifest_verified),
                       "requirements": requirements, "installed": installed},
            "install": install, "build_attestation_checked": False,
            "limits": ["hash and manifest checks bind the bytes to the PINNED descriptor; they are not a signature",
                       "the GitHub build attestation is verified separately with `gh attestation verify`, not by this check",
                       "no GPU validation"]}


def download_and_verify(descriptor: dict, workdir: Path, fetch=fetch_bytes) -> tuple:
    """Download the wheel and manifest, verify both against the descriptor. Returns (wheel_path, wheel_info, manifest). Installs nothing."""
    problems = validate_descriptor(descriptor)
    if problems:
        raise ReleaseError("DESCRIPTOR_INVALID", ", ".join(problems))
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    manifest = verify_manifest(fetch(descriptor["manifest"]["url"], MAX_MANIFEST_BYTES), descriptor)
    data = fetch(descriptor["wheel"]["url"], MAX_WHEEL_BYTES)
    if sha256_bytes(data) != descriptor["wheel"]["sha256"]:
        raise ReleaseError("WHEEL_HASH", "the downloaded wheel does not match the pinned sha256")
    path = workdir / descriptor["wheel"]["filename"]
    path.write_bytes(data)
    info = inspect_wheel(path)
    mismatch = verify_wheel_against_descriptor(info, descriptor)
    if mismatch:
        raise ReleaseError("WHEEL_DESCRIPTOR_MISMATCH", "; ".join(mismatch))
    return path, info, manifest


def install_command(wheel_path: Path, sha256: str, requirements_file: Path) -> list:
    """The exact pip invocation for the already-verified wheel: hashed, wheel-only, no dependency changes, same interpreter."""
    requirements_file.write_text(f"{Path(wheel_path).resolve().as_uri()} --hash=sha256:{sha256}\n", encoding="utf-8")
    return [sys.executable, "-m", "pip", "install", "--no-deps", "--require-hashes", "--only-binary=:all:", "--disable-pip-version-check",
            "--no-input", "-r", str(requirements_file)]


def main(argv: list | None = None) -> int:
    """``python release.py DESCRIPTOR.json [--offline-wheel FILE]``: verify a pinned release (and an installed SDK). Installs nothing."""
    import argparse

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("descriptor")
    parser.add_argument("--wheel", help="verify this local wheel instead of downloading")
    parser.add_argument("--manifest", help="local release-manifest.json")
    args = parser.parse_args(argv)
    descriptor = json.loads(Path(args.descriptor).read_text())
    problems = validate_descriptor(descriptor)
    if problems:
        print(json.dumps({"ok": False, "problems": problems}))
        return 2
    with tempfile.TemporaryDirectory() as tmp:
        try:
            if args.wheel and args.manifest:
                manifest = verify_manifest(Path(args.manifest).read_bytes(), descriptor)
                info = inspect_wheel(Path(args.wheel))
                mismatch = verify_wheel_against_descriptor(info, descriptor)
                if mismatch:
                    raise ReleaseError("WHEEL_DESCRIPTOR_MISMATCH", "; ".join(mismatch))
            else:
                _, info, manifest = download_and_verify(descriptor, Path(tmp))
        except ReleaseError as error:
            print(json.dumps({"ok": False, "code": error.code, "message": error.message}))
            return 3
    requirements = check_requirements(info["requires_dist"], installed_versions())
    installed = verify_installed(descriptor, manifest_verified=True)
    print(json.dumps({"ok": True, "wheel": {k: info[k] for k in ("filename", "sha256", "size", "record_sha256", "rows_sha256")}, "manifest_commit": manifest["commit"],
                      "requirements": requirements, "installed": installed}, indent=1))
    return 0 if installed["verified"] or "SDK_NOT_INSTALLED" in installed["problems"] else 3


if __name__ == "__main__":
    sys.exit(main())
