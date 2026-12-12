"""Strict manifest gate and compatible default behavior."""

import json

import pytest

from atalla.artifacts import manifest


def build(tmp_path, entries, **top):
    root = tmp_path / "root"
    root.mkdir(exist_ok=True)
    (root / "a.txt").write_text("hello")
    file = tmp_path / "manifest.json"
    file.write_text(json.dumps({"manifest_version": "1.0", "artifacts": entries, **top}))
    return root, file


def good(root):
    return {"path": "a.txt", "sha256": manifest.sha256_file(root / "a.txt"), "bytes": 5}


def test_a_well_formed_manifest_passes_both_modes(tmp_path):
    root, file = build(tmp_path, [])
    root, file = build(tmp_path, [good(root)])
    assert manifest.verify_manifest(file, root) == [] and manifest.verify_manifest(file, root, strict=True) == []


def test_empty_artifact_list_is_a_valid_utility_input_but_fails_the_release_gate(tmp_path):
    root, file = build(tmp_path, [])
    assert manifest.verify_manifest(file, root) == []
    assert manifest.verify_manifest(file, root, strict=True) == ["manifest lists no artifacts"]


def test_duplicate_paths_are_always_reported(tmp_path):
    root, _ = build(tmp_path, [])
    entry = good(root)
    root, file = build(tmp_path, [entry, dict(entry)])
    assert manifest.verify_manifest(file, root) == ["duplicate path: a.txt"]


@pytest.mark.parametrize("version", [None, "0.9", "2.0", 1.0])
def test_unknown_manifest_version_fails_only_the_gate(tmp_path, version):
    root, _ = build(tmp_path, [])
    root, file = build(tmp_path, [good(root)], manifest_version=version)
    assert manifest.verify_manifest(file, root) == []
    assert manifest.verify_manifest(file, root, strict=True)[0].startswith("unsupported manifest_version")


@pytest.mark.parametrize("digest", ["", "xyz", "A" * 64, "a" * 63, None, 5])
def test_malformed_hashes_are_reported(tmp_path, digest):
    root, _ = build(tmp_path, [])
    entry = {**good(root), "sha256": digest}
    root, file = build(tmp_path, [entry])
    assert manifest.verify_manifest(file, root)  # checksum mismatch even in the compatible mode
    assert f"malformed sha256: a.txt" in manifest.verify_manifest(file, root, strict=True)


@pytest.mark.parametrize("size", [None, -1, "5", 5.0, True])
def test_missing_or_invalid_byte_counts_fail_the_gate(tmp_path, size):
    root, _ = build(tmp_path, [])
    entry = {**good(root), "bytes": size}
    if size is None:
        entry.pop("bytes")
    root, file = build(tmp_path, [entry])
    assert "missing or invalid bytes: a.txt" in manifest.verify_manifest(file, root, strict=True)


def test_symlinks_and_outside_paths_fail_in_strict_mode_too(tmp_path):
    root, _ = build(tmp_path, [])
    (tmp_path / "outside.txt").write_text("secret")
    (root / "link.txt").symlink_to(tmp_path / "outside.txt")
    digest = manifest.sha256_file(tmp_path / "outside.txt")
    root, file = build(tmp_path, [{"path": "link.txt", "sha256": digest, "bytes": 6}, {"path": "../outside.txt", "sha256": digest, "bytes": 6}])
    problems = manifest.verify_manifest(file, root, strict=True)
    assert "path escapes root: link.txt" in problems and "unsafe path: '../outside.txt'" in problems
