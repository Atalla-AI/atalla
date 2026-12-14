"""Minimal, fail-closed ELF64 inspection in pure Python. It parses bytes; it never loads, executes or ldd's the file."""

from __future__ import annotations

import struct
from dataclasses import dataclass, field

from ..exceptions import SecurityError

MACHINES = {62: "x86_64", 183: "aarch64"}
SHT_DYNSYM, SHT_DYNAMIC, SHT_GNU_VERNEED = 11, 6, 0x6FFFFFFE
DT_NEEDED, DT_SONAME, DT_RPATH, DT_RUNPATH, DT_NULL = 1, 14, 15, 29, 0
MAX_SECTIONS = 512


@dataclass
class ElfInfo:
    machine: str
    soname: str | None = None
    needed: list[str] = field(default_factory=list)
    rpath: list[str] = field(default_factory=list)
    exports: set[str] = field(default_factory=set)
    glibc_max: tuple[int, ...] = ()
    glibcxx_max: tuple[int, ...] = ()


def _cstr(blob: bytes, offset: int) -> str:
    if not 0 <= offset < len(blob):
        raise SecurityError("ELF string offset out of range")
    end = blob.find(b"\0", offset)
    if end < 0:
        raise SecurityError("unterminated ELF string")
    return blob[offset:end].decode("ascii", "strict")


def _version(name: str, prefix: str) -> tuple[int, ...] | None:
    if not name.startswith(prefix):
        return None
    try:
        return tuple(int(p) for p in name[len(prefix):].split("."))
    except ValueError:
        return None


def inspect(data: bytes) -> ElfInfo:
    if len(data) < 64 or data[:4] != b"\x7fELF":
        raise SecurityError("not an ELF file")
    if data[4] != 2 or data[5] != 1:
        raise SecurityError("only little-endian ELF64 is accepted")
    e_type, e_machine = struct.unpack_from("<HH", data, 16)
    if e_type != 3:
        raise SecurityError("not a shared object (ET_DYN)")
    if e_machine not in MACHINES:
        raise SecurityError(f"unsupported machine {e_machine}")
    (shoff,) = struct.unpack_from("<Q", data, 40)
    shentsize, shnum, _shstrndx = struct.unpack_from("<HHH", data, 58)
    if shoff == 0 or shentsize != 64 or not 0 < shnum <= MAX_SECTIONS or shoff + shnum * 64 > len(data):
        raise SecurityError("section headers are missing or malformed")
    sections = [struct.unpack_from("<IIQQQQIIQQ", data, shoff + i * 64) for i in range(shnum)]
    # (name, type, flags, addr, offset, size, link, info, align, entsize)

    def body(section) -> bytes:
        _, _, _, _, offset, size, *_ = section
        if offset + size > len(data):
            raise SecurityError("section extends past the end of the file")
        return data[offset:offset + size]

    info = ElfInfo(machine=MACHINES[e_machine])
    for index, section in enumerate(sections):
        kind, link = section[1], section[6]
        if kind == SHT_DYNAMIC:
            strings = body(sections[link]) if link < shnum else b""
            blob = body(section)
            for i in range(0, len(blob) - 15, 16):
                tag, value = struct.unpack_from("<qQ", blob, i)
                if tag == DT_NULL:
                    break
                if tag == DT_NEEDED:
                    info.needed.append(_cstr(strings, value))
                elif tag == DT_SONAME:
                    info.soname = _cstr(strings, value)
                elif tag in (DT_RPATH, DT_RUNPATH):
                    info.rpath.append(_cstr(strings, value))
        elif kind == SHT_DYNSYM:
            strings = body(sections[link]) if link < shnum else b""
            blob = body(section)
            for i in range(24, len(blob) - 23, 24):  # entry 0 is the null symbol
                st_name, st_info, _other, st_shndx = struct.unpack_from("<IBBH", blob, i)
                if st_shndx != 0 and (st_info >> 4) in (1, 2):  # defined, GLOBAL or WEAK
                    info.exports.add(_cstr(strings, st_name))
        elif kind == SHT_GNU_VERNEED:
            strings = body(sections[link]) if link < shnum else b""
            blob = body(section)
            offset, count = 0, section[7]
            for _ in range(count):
                _version_no, cnt, _file, aux, nxt = struct.unpack_from("<HHIII", blob, offset)
                a = offset + aux
                for _ in range(cnt):
                    _hash, _flags, _other, name, anext = struct.unpack_from("<IHHII", blob, a)
                    label = _cstr(strings, name)
                    for prefix, attr in (("GLIBC_", "glibc_max"), ("GLIBCXX_", "glibcxx_max")):
                        parsed = _version(label, prefix)
                        if parsed and parsed > getattr(info, attr):
                            setattr(info, attr, parsed)
                    if anext == 0:
                        break
                    a += anext
                if nxt == 0:
                    break
                offset += nxt
    return info
