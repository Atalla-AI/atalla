"""verify_manifest must treat the manifest as untrusted input."""

import json

from atalla.artifacts import manifest


def make(tmp_path, entries):
    root = tmp_path / "root"
    root.mkdir(exist_ok=True)
    file = tmp_path / "manifest.json"
    file.write_text(json.dumps({"artifacts": entries}))
    return root, file


def test_matching_artifacts_verify(tmp_path):
    root, _ = make(tmp_path, [])
    (root / "a.txt").write_text("hello")
    entry = {"path": "a.txt", "sha256": manifest.sha256_file(root / "a.txt"), "bytes": 5}
    root, file = make(tmp_path, [entry])
    assert manifest.verify_manifest(file, root) == []


def test_changed_and_missing_files_are_reported(tmp_path):
    root, _ = make(tmp_path, [])
    (root / "a.txt").write_text("hello")
    good = manifest.sha256_file(root / "a.txt")
    (root / "a.txt").write_text("hellO")
    root, file = make(tmp_path, [{"path": "a.txt", "sha256": good}, {"path": "gone.txt", "sha256": good}])
    assert manifest.verify_manifest(file, root) == ["checksum mismatch: a.txt", "missing: gone.txt"]


def test_size_mismatch_is_reported(tmp_path):
    root, _ = make(tmp_path, [])
    (root / "a.txt").write_text("hello")
    entry = {"path": "a.txt", "sha256": manifest.sha256_file(root / "a.txt"), "bytes": 99}
    root, file = make(tmp_path, [entry])
    assert manifest.verify_manifest(file, root) == ["size mismatch: a.txt"]


def test_paths_that_leave_the_root_are_rejected_even_when_the_hash_matches(tmp_path):
    (tmp_path / "outside.txt").write_text("secret")
    digest = manifest.sha256_file(tmp_path / "outside.txt")
    root, file = make(tmp_path, [
        {"path": "../outside.txt", "sha256": digest},
        {"path": str(tmp_path / "outside.txt"), "sha256": digest},
        {"path": "a/../../outside.txt", "sha256": digest},
        {"path": "a\\b", "sha256": digest},
        {"path": "", "sha256": digest},
        {"sha256": digest},
    ])
    problems = manifest.verify_manifest(file, root)
    assert len(problems) == 6 and all(p.startswith("unsafe path") for p in problems)


def test_symlink_escape_is_rejected(tmp_path):
    (tmp_path / "outside.txt").write_text("secret")
    digest = manifest.sha256_file(tmp_path / "outside.txt")
    root, file = make(tmp_path, [{"path": "link.txt", "sha256": digest}])
    (root / "link.txt").symlink_to(tmp_path / "outside.txt")
    assert manifest.verify_manifest(file, root) == ["path escapes root: link.txt"]


def test_malformed_manifests_return_problems_instead_of_raising(tmp_path):
    root = tmp_path
    for text in ("not json", "[]", '{"artifacts": 5}', '{"artifacts": ["x", 3]}'):
        (tmp_path / "m.json").write_text(text)
        problems = manifest.verify_manifest(tmp_path / "m.json", root)
        assert problems and all(isinstance(p, str) for p in problems)
    assert manifest.verify_manifest(tmp_path / "absent.json", root) == ["unreadable manifest: FileNotFoundError"]


def test_profile_top_values_do_not_leak_pii_candidates():
    """A profile node placed before redaction must not copy raw e-mails/phones into report.json."""
    import polars as pl

    from atalla.datasets import profiling

    frame = pl.DataFrame({"text": ["mail jane@example.org", "mail jane@example.org", "call 415-555-0134", "plain"]})
    values = [v["value"] for v in profiling.profile(frame)["column_stats"][0]["top_values"]]
    assert not any("@example.org" in v or "0134" in v for v in values), values
    assert "mail [EMAIL]" in values and "plain" in values  # counts are kept, only the candidates are masked
