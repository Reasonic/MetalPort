"""Replay both machine-only layouts for a complete NVRTC target.

The earlier SM89 manifests pin every CUDA source and compile unit. Only
the target and the generated binaries can vary. Never skip a failed case.
"""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import struct
import tempfile

import torch
import metalport
from metalport.benchmark import runtime_info
from metalport.compiler import fatbin, use_compiler
from metalport.compiler.sass_targets import ENTRY_PREFIX
from .binary import FORMATS, PANELS, probe
from .sm89_replay import run_panel
from .verify import read


def fingerprint(data):
    return sha256(data).hexdigest()


def inventory(root, arch, panel):
    """Require the same source bytes, tools, symbols, order and target."""
    reference = read("nvrtc" + ("-reserve" if panel == "reserve" else ""))
    ptx = root / "ptx"
    source_arch = 90 if arch in (100, 101, 120) else arch
    actual = (
        reference if arch == 89 else json.loads((ptx / f"{panel}.json").read_text())
    )
    native_ptx = actual["nvrtc"] == "12.8.93"
    if native_ptx:
        from .nvrtc import WHEEL_128

        assert arch in (100, 101, 120)
        reference = dict(reference, nvrtc="12.8.93", wheel=WHEEL_128)
        source_arch = arch
    assert dict(actual, rows=[]) == dict(reference, rows=[])
    assert len(actual["rows"]) == len(reference["rows"]) == 200
    rows = []
    for i, (old, new) in enumerate(zip(reference["rows"], actual["rows"])):
        asm = (ptx / panel / f"{i}.ptx").read_bytes()
        assert old["id"] == i and old["compiled"]
        assert new == dict(old, arch=source_arch, ptx=fingerprint(asm))
        assert f".target sm_{source_arch}".encode() in asm.splitlines()
        if native_ptx:
            assert b".version 8.7" in asm.splitlines()
        blobs = [
            (root / "bin" / panel / f"{i}.{layout}").read_bytes()
            for layout in FORMATS[3:]
        ]
        elf, packed = blobs
        flags = struct.unpack_from("<I", elf, 48)[0]
        if arch in (100, 101, 120):
            from metalport.compiler import sass_blackwell

            assert elf.startswith(sass_blackwell.IDENT) and sass_blackwell.profile(
                arch, flags
            )
        else:
            assert flags == arch * 0x10001 | 0x500
        assert fatbin.unpack(packed, 131072) == ("cubin", elf)
        rows.append([new["ptx"], *map(fingerprint, blobs)])
    return dict(
        **(dict(nvrtc=actual["nvrtc"]) if native_ptx else {}),
        manifest=actual["manifest"],
        files_sha256=fingerprint(json.dumps(rows).encode()),
    )


def measure(root, arch, seed, pairs, output, *, ptx_only=False):
    info = runtime_info(torch)
    inputs = {panel: inventory(root, arch, panel) for panel in PANELS}
    report = dict(
        arch=arch,
        seed=seed,
        pairs=pairs,
        software=info,
        inputs=inputs,
        implicit_fallback=False,
        guard_seed=984173,
        results=[],
    )
    if ptx_only:
        assert all(m.get("nvrtc") == "12.8.93" for m in inputs.values())
        report["format"] = "ptx"
    with (
        tempfile.TemporaryDirectory() as tmp,
        torch.inference_mode(),
        use_compiler(),
        metalport.enable("mps") as state,
    ):
        report["probes"] = (
            []
            if ptx_only
            else [probe(root / "bin", state, i, Path(tmp)) for i in range(50)]
        )
        for panel in PANELS:
            report["results"].extend(
                run_panel(
                    root / ("ptx" if ptx_only else "bin"),
                    panel,
                    range(200),
                    state,
                    pairs=pairs,
                    ptx_only=ptx_only,
                    seed=seed,
                    guard_seed=report["guard_seed"],
                )
            )
        torch.mps.synchronize()
    assert runtime_info(torch) == info
    assert inputs == {panel: inventory(root, arch, panel) for panel in PANELS}
    output.write_text(json.dumps(report, separators=(",", ":")) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "root", type=Path, help="Target directory containing ptx/ and bin/"
    )
    parser.add_argument("output", type=Path)
    parser.add_argument("--arch", type=int, choices=sorted(ENTRY_PREFIX), required=True)
    parser.add_argument("--seed", type=int, default=15942000)
    parser.add_argument("--pairs", type=int, default=32)
    parser.add_argument(
        "--ptx-only",
        action="store_true",
        help="Replay direct NVRTC 12.8.93 PTX separately from machine images",
    )
    args = parser.parse_args()
    if (
        not __debug__
        or args.pairs < 1
        or not torch.backends.mps.is_available()
        or os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") != "0"
    ):
        parser.error(
            "Requires MPS, assertions, a positive pair count and disabled implicit fallback"
        )
    torch.set_num_threads(1)
    measure(
        args.root, args.arch, args.seed, args.pairs, args.output, ptx_only=args.ptx_only
    )


if __name__ == "__main__":
    main()
