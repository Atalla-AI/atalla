"""Fail-closed loader for an optional native Atalla library (libatalla_cuda.so).

Importing this module loads nothing and touches no GPU. ``load`` verifies an *approved manifest* against the exact bytes, then maps THOSE bytes
(from a sealed in-memory file), so a file swapped on disk after the check cannot be what runs. No download, no search path, no CPU fallback here:
anything unexpected raises ``NativeUnavailable`` and the caller decides (strict GPU mode never falls back).
"""

from __future__ import annotations

import ctypes
import fcntl
import hashlib
import os
import platform
import stat
import threading
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from ..exceptions import AtallaError
from . import elf

MAX_BYTES = 64 * 2**20
SEALS = getattr(fcntl, "F_SEAL_SEAL", 1) | getattr(fcntl, "F_SEAL_SHRINK", 2) | getattr(fcntl, "F_SEAL_GROW", 4) | getattr(fcntl, "F_SEAL_WRITE", 8)
REQUIRED_SYMBOLS = ("atalla_abi_version", "atalla_last_error", "atalla_row_fingerprint", "atalla_numeric_quality_scan")


class NativeUnavailable(AtallaError):
    """The native library cannot be used safely. The message says why; there is no fallback in this module."""


class NativeManifest(BaseModel):
    """What an approved artifact must look like. An entry is added to ``APPROVED`` only by a reviewed release."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    name: str = Field(pattern=r"^[A-Za-z0-9_.-]{1,64}$")
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    bytes: int = Field(gt=0, le=MAX_BYTES)
    abi: int = Field(ge=1)
    sm: tuple[str, ...] = ("sm_120",)
    memory_space: Literal["device", "host"] = "device"  # "host" is only for a CPU reference build used in tests
    platform: Literal["linux-x86_64"] = "linux-x86_64"
    glibc_max: tuple[int, ...] = (2, 34)
    allowed_needed: tuple[str, ...] = ()
    symbols: tuple[str, ...] = REQUIRED_SYMBOLS
    source_commit: str = Field(pattern=r"^[0-9a-f]{40}$")
    status: Literal["EXPERIMENTAL", "VALIDATED"] = "EXPERIMENTAL"


# No artifact is approved until a release PR adds its manifest here. Nothing can be loaded in strict mode before that.
APPROVED: tuple[NativeManifest, ...] = ()

_lock = threading.Lock()
_loaded: dict[str, "NativeLibrary"] = {}


class NativeLibrary:
    def __init__(self, manifest: NativeManifest, cdll: ctypes.CDLL, fd: int):
        self.manifest, self.cdll, self._fd = manifest, cdll, fd

    def close_descriptor(self) -> None:
        """Release the sealed file descriptor. The mapping stays valid; the library is never unloaded in-process."""
        if self._fd >= 0:
            os.close(self._fd)
            self._fd = -1


def _host_glibc() -> tuple[int, ...]:
    try:
        text = os.confstr("CS_GNU_LIBC_VERSION") or ""
        return tuple(int(p) for p in text.split()[-1].split("."))
    except (ValueError, OSError, IndexError):
        raise NativeUnavailable("cannot determine the host glibc version") from None


def _check_file(path: Path) -> None:
    if not path.is_absolute():
        raise NativeUnavailable("the library path must be absolute")
    info = os.lstat(path)
    if stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode):
        raise NativeUnavailable("the library must be a regular file, not a link")
    if info.st_uid not in (0, os.getuid()):
        raise NativeUnavailable("the library must be owned by the current user or root")
    if info.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
        raise NativeUnavailable("the library must not be group- or world-writable")
    parent = os.stat(path.parent)
    if parent.st_mode & stat.S_IWOTH and not parent.st_mode & stat.S_ISVTX:
        raise NativeUnavailable("the library's folder is world-writable")


def load(path, approved: tuple[NativeManifest, ...] | None = None, *, device_capability: tuple[int, int] | None = None,
         strict_device: bool = True) -> NativeLibrary:
    """Load ``path`` only if its exact bytes match one approved manifest and every compatibility check passes."""
    approved = APPROVED if approved is None else approved
    if not approved:
        raise NativeUnavailable("no native artifact is approved in this SDK build")
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise NativeUnavailable("native artifacts are linux-x86_64 only")
    path = Path(path)
    _check_file(path)
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    descriptor = os.open(path, flags)
    try:
        status = os.fstat(descriptor)
        if not stat.S_ISREG(status.st_mode) or status.st_size > MAX_BYTES:
            raise NativeUnavailable("the library is not a regular file within the size limit")
        data = b""
        while len(data) < status.st_size:
            chunk = os.read(descriptor, min(1 << 20, status.st_size - len(data)))
            if not chunk:
                break
            data += chunk
        if len(data) != status.st_size or os.read(descriptor, 1):
            raise NativeUnavailable("the library changed while it was being read")
    finally:
        os.close(descriptor)
    digest = hashlib.sha256(data).hexdigest()
    matches = [m for m in approved if m.sha256 == digest]
    if not matches:
        raise NativeUnavailable("the library's SHA-256 is not an approved artifact")
    manifest = matches[0]
    if len(data) != manifest.bytes:
        raise NativeUnavailable("size differs from the approved manifest")
    try:
        info = elf.inspect(data)
    except AtallaError as error:
        raise NativeUnavailable(f"ELF inspection failed: {error}") from None
    if info.machine != "x86_64":
        raise NativeUnavailable(f"wrong architecture {info.machine}")
    if info.rpath:
        raise NativeUnavailable("RPATH/RUNPATH is not allowed")
    extra = sorted(set(info.needed) - set(manifest.allowed_needed))
    if extra:
        raise NativeUnavailable(f"unexpected shared-library dependencies: {', '.join(extra)}")
    if info.glibc_max and info.glibc_max > manifest.glibc_max:
        raise NativeUnavailable("the library needs a newer glibc than its manifest allows")
    if info.glibc_max and info.glibc_max > _host_glibc():
        raise NativeUnavailable("the library needs a newer glibc than this host provides")
    missing = sorted(set(manifest.symbols) - info.exports)
    if missing:
        raise NativeUnavailable(f"missing exported symbols: {', '.join(missing)}")
    if manifest.memory_space == "device":
        if device_capability is None:
            if strict_device:
                raise NativeUnavailable("a device library needs a measured GPU compute capability")
        elif f"sm_{device_capability[0]}{device_capability[1]}" not in manifest.sm:
            raise NativeUnavailable(f"GPU sm_{device_capability[0]}{device_capability[1]} is not in the artifact's targets {manifest.sm}")
    with _lock:
        known = _loaded.get(manifest.name)
        if known is not None:
            if known.manifest.sha256 != digest:
                raise NativeUnavailable("a different build of this provider is already loaded in this process")
            return known
        if _loaded:
            raise NativeUnavailable("another native provider is already loaded in this process")
        fd = os.memfd_create("atalla-native", getattr(os, "MFD_CLOEXEC", 1) | getattr(os, "MFD_ALLOW_SEALING", 2))
        try:
            os.write(fd, data)
            fcntl.fcntl(fd, getattr(fcntl, "F_ADD_SEALS", 1033), SEALS)
            cdll = ctypes.CDLL(f"/proc/self/fd/{fd}")
        except OSError as error:
            os.close(fd)
            raise NativeUnavailable(f"the dynamic loader refused the library: {error}") from None
        cdll.atalla_abi_version.restype = ctypes.c_int
        if cdll.atalla_abi_version() != manifest.abi:
            os.close(fd)
            raise NativeUnavailable("the library's ABI version differs from its manifest")
        library = NativeLibrary(manifest, cdll, fd)
        _loaded[manifest.name] = library
        return library


def loaded() -> dict[str, NativeLibrary]:
    return dict(_loaded)
