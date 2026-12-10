"""Explicitly authorized Hugging Face dataset-repository transfer.

Credentials come from ``hf auth login`` or ``HF_TOKEN``; they are never accepted
as arguments here, logged or returned. Nothing is uploaded without ``confirm=True``.
"""

from pathlib import Path

from ..artifacts.manifest import sha256_file
from ..exceptions import AtallaError, SecurityError


def _api():
    try:
        from huggingface_hub import HfApi
    except ImportError as error:
        raise AtallaError("install the cloud extra: pip install atalla-ai[cloud]") from error
    return HfApi()


def upload(files: list[str | Path], repo_id: str, *, confirm: bool = False,
           prefix: str = "", api=None) -> dict:
    """Upload files to a PRIVATE dataset repository and return the commit revision."""
    if not confirm:
        raise SecurityError("uploading sends data to Hugging Face; pass confirm=True")
    paths = [Path(f).resolve() for f in files]
    missing = [str(p.name) for p in paths if not p.is_file()]
    if missing:
        raise AtallaError(f"files not found: {missing}")
    api = api or _api()
    api.create_repo(repo_id, repo_type="dataset", private=True, exist_ok=True)
    if not api.repo_info(repo_id, repo_type="dataset").private:
        raise SecurityError(f"{repo_id} is public; refusing to upload")
    uploaded, revision = [], None
    for path in paths:
        target = f"{prefix.strip('/')}/{path.name}".lstrip("/")
        commit = api.upload_file(path_or_fileobj=str(path), path_in_repo=target,
                                 repo_id=repo_id, repo_type="dataset")
        revision = commit.oid
        uploaded.append({"path": target, "sha256": sha256_file(path), "bytes": path.stat().st_size})
    return {"repo_id": repo_id, "revision": revision, "files": uploaded}


def download(repo_id: str, filename: str, revision: str, destination: str | Path,
             expected_sha256: str | None = None, api=None) -> Path:
    """Download one file at a pinned revision, optionally verifying its checksum."""
    api = api or _api()
    local = Path(api.hf_hub_download(repo_id, filename, repo_type="dataset",
                                     revision=revision, local_dir=str(destination)))
    if expected_sha256 and sha256_file(local) != expected_sha256:
        local.unlink()
        raise SecurityError("downloaded file does not match the expected checksum")
    return local
