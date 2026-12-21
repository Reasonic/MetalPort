"""Audit offline cuobjdump reports against the linked.ptx contract."""

import argparse
import hashlib
import json
from pathlib import Path
import re
from metalport.compiler import sass, sass_module
from metalport.compiler.ptx import load_image
from metalport.runtime import Unsupported


def check(text, relocatable):
    entries = {}
    relocations = {}
    owner = None
    for line in text.splitlines():
        if line.startswith(".nv.info."):
            owner = line.split(".")[-1]
            assert owner not in entries
            entries[owner] = []
        if line.startswith(".section "):
            owner = None
            if line.startswith((".section .rel.text.", ".section .rela.text.")):
                owner = line.split()[1]
                assert owner not in relocations
                relocations[owner] = []
        if "Ordinal :" in line:
            a, b, c = re.findall(r"(?:Ordinal|Offset|Size)\s+:\s+(0x[0-9a-f]+)", line)
            entries[owner].append([int(t, 16) for t in (a, b, c)])
        if owner in relocations and line.startswith("0x") and "R_CUDA_" in line:
            offset, symbol, kind, *addend = line.split()
            assert int(offset, 16) % 16 == 0
            relocations[owner].append(
                [int(offset, 16), symbol, kind, *[int(x, 16) for x in addend]]
            )
    for key in ("first", "second"):
        assert sorted(entries[key]) == [[0, 0, 8], [1, 8, 4], [2, 16, 8]]
        if relocatable:
            assert sorted(relocations[".rel.text." + key]) == [
                [176, "adjust", "R_CUDA_ABS47_34"],
                [224, "cells", "R_CUDA_ABS24_40"],
                [256, "cells", "R_CUDA_ABS24_40"],
            ]
            assert sorted(relocations[".rela.text." + key]) == [
                [144, key, "R_CUDA_ABS32_LO_32", 192],
                [160, key, "R_CUDA_ABS32_HI_32", 192],
            ]
    if relocatable:
        assert (
            relocations[".rel.text.adjust"] == [[0, "bias", "R_CUDA_CONST_FIELD19_40"]]
            and len(relocations) == 5
        )
    else:
        assert not relocations
    return dict(entries=entries, relocations=relocations)


def reject_invalid(data):
    elf = sass._ELF.unpack_from(data)
    h, p, names = sass._payload(data, elf[6], elf[5] or len(data))

    def start(name):
        return h[1 + names.index(name)][4]

    tests = {
        "unaligned parameter": start(b".nv.info.first") + 34,
        "parameter bank": start(b".nv.info.second") + 12,
        "wrong exit": start(b".nv.info.second") + 80,
        "entry binding": start(b".symtab")
        + 24 * (h[1 + names.index(b".text.first")][7] & 0xFFFFFF)
        + 5,
        "register count": start(b".nv.info") + 8,
    }
    if elf[1] == 1:
        tests.update(
            {
                "addend": start(b".rela.text.first") + 16,
                "misaligned relocation": start(b".rel.text.second"),
                "relocation type": start(b".rel.text.first") + 8,
                "helper symbol": start(b".rel.text.adjust") + 12,
                "missing target": start(b".rel.text.second") + 44,
            }
        )
    else:
        tests.update(
            {
                "program span": elf[5] + 56 + 32,
                "literal relocation": start(b".nv.rel.action"),
            }
        )
    errors = {}
    for name, pos in tests.items():
        bad = bytearray(data)
        bad[pos] ^= 1
        try:
            sass_module.images(bytes(bad))
        except Unsupported as exc:
            errors[name] = str(exc)
        else:
            raise AssertionError(name)
    return errors


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    rows = {}
    for key in ("linked", "relocatable"):
        text = (args.folder / (key + ".elf")).read_text()
        row = check(text, key == "relocatable")
        path = args.folder / (key + ".cubin")
        row["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        kind, entries = load_image(str(path))
        row["selected"] = sorted(entry[0] for entry in entries)
        assert kind == "sass" and row["selected"] == ["first", "second"]
        row["rejections"] = reject_invalid(path.read_bytes())
        for a, b in (
            [("0xb0    adjust", "0xb1    adjust")]
            if key == "relocatable"
            else [("Offset  : 0x10", "Offset  : 0xc")]
        ):
            try:
                check(text.replace(a, b, 1), key == "relocatable")
            except AssertionError:
                pass
            else:
                raise AssertionError("Bad ABI accepted")
        rows[key] = row
    args.dest.write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
