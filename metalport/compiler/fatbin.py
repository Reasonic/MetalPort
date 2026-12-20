"""Bounded CUDA 12 fatbinary reader. No driver, linker or dynamic loading."""

import re
import struct

from .ir import require
from . import sass_blackwell

LIMIT = 16 << 20
_HEADER = struct.Struct("<IHHQ")
_IMAGE = struct.Struct("<HHIQIIHHIIIQQQ")
_PTX_OPTIONS = struct.pack("<QQ", 72, 0)


def _inflate(data, size):
    """Decode one raw block, including overlapping backreferences."""
    pos = 0
    out = bytearray()

    def length(n):
        nonlocal pos
        if n == 15:
            while True:
                require(pos < len(data), "Truncated length")
                extra = data[pos]
                pos += 1
                n += extra
                if extra != 255:
                    break
        return n

    while pos < len(data):
        token = data[pos]
        pos += 1
        n = length(token >> 4)
        require(pos + n <= len(data) and len(out) + n <= size, "Invalid literal run")
        out.extend(data[pos : pos + n])
        pos += n
        if pos == len(data):
            require(len(out) == size and token & 15 == 0 and n, "Invalid final run")
            return bytes(out)
        require(pos + 2 <= len(data), "Truncated backreference")
        offset = data[pos] | data[pos + 1] << 8
        pos += 2
        n = length(token & 15) + 4
        require(
            0 < offset <= len(out) and len(out) + n <= size, "Invalid backreference"
        )
        start = len(out) - offset
        out.extend(
            (out[start : start + min(n, offset)] * ((n + offset - 1) // offset))[:n]
        )
    require(False, "Missing final run")


def unpack(data, text_limit):
    """Return a single PTX image or the sole machine image. Never splice profiles."""
    require(_HEADER.size <= len(data) <= LIMIT, "Invalid fatbinary length")
    magic, version, pos, length = _HEADER.unpack_from(data)
    require(
        (magic, version, pos, length) == (0xBA55ED50, 1, 16, len(data) - 16),
        "Invalid fatbinary header",
    )
    images = {}
    budget = LIMIT
    while pos < len(data):
        require(
            pos + 64 <= len(data) and len(images) < 16, "Invalid image count or header"
        )
        (
            kind,
            version,
            header,
            padded,
            packed,
            options,
            minor,
            major,
            arch,
            name,
            namesize,
            flags,
            reserved,
            size,
        ) = _IMAGE.unpack_from(data, pos)
        modern = arch in sass_blackwell.TARGETS
        require(
            kind in (1, 2)
            and version == 0x101
            and (flags == 0x1000011 if modern else flags in (17, 0x2011))
            and not (name or namesize or reserved),
            "Unsupported fatbinary image",
        )
        require(
            (kind, arch) not in images
            and (modern or arch in (70, 72, 75, 80, 86, 87, 89, 90)),
            "Ambiguous or unsupported image profile",
        )
        if modern:
            extra = data[pos + 64 : pos + 96]
            require(
                kind == 2
                and not images
                and pos + 96 + padded == len(data)
                and (header, options, major, minor) == (96, 64, 1, 8)
                and extra[:8] == struct.pack("<II", 72, 16)
                and extra[8] == 0
                and extra[9:25] in sass_blackwell.COMPAT
                and extra[25:] == bytes(7),
                "Invalid Blackwell fatbinary",
            )
        elif kind == 1:
            require(
                header == 80
                and options == 64
                and data[pos + 64 : pos + 80] == _PTX_OPTIONS,
                "Unsupported PTX options",
            )
        else:
            require(
                header == 64 and options == 0 and (major, minor) == (1, 7),
                "Unsupported cubin header",
            )
        pos += header
        require(
            padded and padded % 8 == 0 and pos + padded <= len(data),
            "Invalid image length",
        )
        payload = data[pos : pos + padded]
        pos += padded
        limit = min(budget, text_limit + 8) if kind == 1 else budget
        if flags & 0x2000:
            require(
                0 < packed <= padded
                and padded - packed < 8
                and not any(payload[packed:])
                and 0 < size <= limit,
                "Invalid compressed image",
            )
            payload = _inflate(payload[:packed], size)
        else:
            require(
                not packed and not size and padded <= limit,
                "Invalid uncompressed image",
            )
        budget -= len(payload)
        if modern:
            require(
                len(payload) >= 64
                and payload.startswith(sass_blackwell.IDENT)
                and sass_blackwell.profile(
                    arch, struct.unpack_from("<I", payload, 48)[0]
                ),
                "Inconsistent Blackwell ELF profile",
            )
            sh = struct.unpack_from("<Q", payload, 40)[0]
            require(64 <= sh <= len(payload) - 640)
            start, extent = struct.unpack_from("<QQ", payload, sh + 9 * 64 + 24)
            require(
                extent == 16 and payload[start : start + extent] == extra[9:25],
                "Inconsistent Blackwell compatibility record",
            )
            images[kind, arch] = payload
        elif kind == 1:
            text = payload.rstrip(b"\0")
            require(
                0 < len(text) <= text_limit
                and 1 <= len(payload) - len(text) <= (1 if packed else 8)
                and b"\0" not in text,
                "Invalid PTX termination",
            )
            tokens = re.sub(rb"//[^\n]*", b"", text).split(None, 4)
            require(
                tokens[:4]
                == [
                    b".version",
                    f"{major}.{minor}".encode(),
                    b".target",
                    f"sm_{arch}".encode(),
                ],
                "PTX profile mismatch",
            )
            images[kind, arch] = text
        else:
            require(
                len(payload) >= 64
                and payload[:9] == b"\x7fELF\x02\x01\x013\x07"
                and payload[16:20] == b"\x02\0\xbe\0"
                and payload[48] == arch,
                "Inconsistent CUDA ELF profile",
            )
            images[kind, arch] = payload
    portable = [payload for (kind, _), payload in images.items() if kind == 1]
    require(len(portable) == 1 or len(images) == 1, "Expected one unambiguous module")
    return ("ptx", portable[0]) if portable else ("cubin", next(iter(images.values())))
