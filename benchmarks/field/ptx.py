"""Launch only NVIDIA-emitted PTX. CUDA bodies are not loaded by this test."""

import argparse
import json
import os
import re
import tempfile
from collections import Counter
from pathlib import Path

import torch

import metalport
from benchmarks.compatibility.fetch import digest
from benchmarks.field import guards, held, numerical, oracles, reserve_checks
from benchmarks.field.corpus import LOCK, RESERVE
from benchmarks.field.verify import read
from metalport import cupy_ops as cp
from metalport.benchmark import runtime_info
from metalport.compiler import use_compiler
from metalport.runtime import Unsupported


def fused_yuv(inputs):
    """NVRTC contracts the YUV conversion into four binary64 FMAs.
    Compute each once-rounded result independently on the CPU."""
    try:
        from math import fma
    except ImportError:  # Python 3.11 and 3.12
        from fractions import Fraction

        def fma(x, y, z):
            return float(Fraction(x) * Fraction(y) + Fraction(z))

    image, _, h, w, _, channels, uv_order = inputs
    assert channels == 4
    pixels = image[:h].tolist()
    pairs = image[h:].view(h // 2, w // 2, 2).tolist()
    out = []
    for y, line in enumerate(pixels):
        for x, byte in enumerate(line):
            a, b = pairs[y // 2][x // 2]
            u, v = (a - 128, b - 128) if uv_order else (b - 128, a - 128)
            lum = (byte - 16) * 1.164
            out.append(
                [
                    fma(1.596, v, lum),
                    fma(-0.391, u, fma(-0.813, v, lum)),
                    fma(2.018, u, lum),
                    255,
                ]
            )
    return torch.tensor(out, dtype=torch.float64).clamp(0, 255).byte().view(h, w, 4)


def load_groups(paths, rows, ops, size):
    """Pack independent NVRTC bodies. Keep module-scope declarations isolated."""
    groups = []
    pending = []
    for i, path in enumerate(paths):
        data = path.read_bytes()
        assert digest(data) == rows[i]["ptx"]
        text = re.sub(r"//[^\n]*", "", data.decode("ascii"))
        header, sep, body = text.partition(".address_size 64")
        assert sep and header.split() == [".version", "8.5", ".target", "sm_89"]
        entry = re.search(r"\.entry\s+([^\s(]+)", body)
        assert entry
        item = (i, entry[1], body)
        if not re.match(r"\s*(?:\.(?:weak|visible)\s+)?\.entry\s+", body):
            groups.append([item])
            continue
        if (len(pending) >= size or sum(len(x[2]) for x in pending) + len(body) > 130000):
            groups.append(pending)
            pending = []
        pending.append(item)
    if pending:
        groups.append(pending)
    with tempfile.TemporaryDirectory() as tmp:
        for j, group in enumerate(groups):
            path = Path(tmp) / f"{j}.ptx"
            data = (".version 8.5\n.target sm_89\n.address_size 64\n" +
                    "\n".join(body for _, _, body in group)).encode()
            path.write_bytes(data)
            module = cp.RawModule(path=str(path))
            module.compile()
            assert len(module._kernels) == len(group)
            for i, name, _ in group:
                ops[i] = module.get_function(name)
                rows[i].update(group=digest(data), entries=len(group))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--cache", type=Path, default=Path(".cache/ptx"))
    parser.add_argument("--count", type=int, default=2)
    parser.add_argument("--seed", type=int, default=850100)
    parser.add_argument("--bundle", type=int, default=1,
                        help="Load independent functions under one header, up to 64 per module")
    a = parser.parse_args()
    if not 1 <= a.bundle <= 64:
        parser.error("Expected a bundle size from 1 to 64")
    if not __debug__:
        parser.error("PTX checks require Python assertions")
    assert (
        torch.backends.mps.is_available()
        and a.count >= 2
        and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "0"
    )
    torch.set_num_threads(1)
    info = runtime_info(torch)
    results = []
    with torch.inference_mode(), use_compiler(), metalport.enable("mps") as state:
        for panel, manifest, prior, groups in [
            (
                "primary",
                LOCK,
                "nvrtc",
                (
                    numerical.probes,
                    numerical.layouts,
                    numerical.voxels,
                    oracles.operators,
                ),
            ),
            ("reserve", RESERVE, "nvrtc-reserve", (held.probes, reserve_checks.probes)),
        ]:
            index = json.loads((a.cache / (panel + ".json")).read_bytes())
            assert index["manifest"] == manifest and index["nvrtc"] == "12.6.77"
            ops = {}
            rows = []
            for i, (item, ref) in enumerate(
                zip(index["rows"], read(prior)["rows"], strict=True)
            ):
                assert all(
                    item[k] == ref[k]
                    for k in ("entry", "program", "source", "compiled", "id", "arch")
                )
                path = a.cache / panel / f"{i}.ptx"
                assert digest(path.read_bytes()) == item["ptx"] == ref["ptx"]
                row = dict(
                    id=i, panel=panel, ptx=item["ptx"], passed=0, failed=0, guards={}
                )
                rows.append(row)
                if a.bundle > 1:
                    continue
                try:
                    mod = cp.RawModule(path=str(path))
                    mod.compile()
                    (symbol,) = mod._kernels
                    ops[i] = mod.get_function(symbol)
                except Unsupported as exc:
                    row["rejected"] = str(exc).splitlines()[0][:128]
            assert len(rows) == 200
            if a.bundle > 1:
                load_groups([a.cache / panel / f"{i}.ptx" for i in range(200)], rows, ops, a.bundle)
            print(panel, len(ops), "built", flush=True)
            for j in range(a.count):
                torch.manual_seed(a.seed + j)
                for group in groups:
                    for i, *args in group(j % 2):
                        if i not in ops:
                            continue
                        op = ops[i]
                        row = rows[i]
                        before = state.counts["compiler/llvm_metal"]
                        try:
                            if panel == "primary" and i == 71:
                                expected = fused_yuv(args[0])
                                source = args[1][1]
                                delta = (source.int() - expected.int()).abs()
                                row["unfused_different_bytes"] = row.get(
                                    "unfused_different_bytes", 0
                                ) + int(delta.count_nonzero())
                                row["unfused_different_launches"] = row.get(
                                    "unfused_different_launches", 0
                                ) + int(delta.any())
                                row["unfused_max_delta"] = max(
                                    row.get("unfused_max_delta", 0), int(delta.max())
                                )
                                row["output_bytes"] = (
                                    row.get("output_bytes", 0) + source.numel()
                                )
                                args[1] = {1: expected}
                            err = numerical.check_launch(op.compiled, op, *args)
                            assert state.counts["compiler/llvm_metal"] == before + 1
                            if j < 2:
                                inputs, outputs, grid, block, *extra = args
                                for slot, member, cut in guards.cuts(inputs, outputs):
                                    reason = guards.probe(
                                        i,
                                        inputs,
                                        grid,
                                        block,
                                        extra[0] if extra else 0,
                                        panel == "reserve",
                                        True,
                                        slot,
                                        member,
                                        cut,
                                        8,
                                        prepared=op,
                                    )
                                    row["guards"][reason] = (
                                        row["guards"].get(reason, 0) + 1
                                    )
                            row["passed"] += 1
                            row["max_abs"] = max(row.get("max_abs", 0), err)
                        except Exception as exc:
                            if not row["failed"]:
                                print(
                                    panel,
                                    i,
                                    type(exc).__name__,
                                    str(exc)[:95],
                                    flush=True,
                                )
                                row["failure"] = str(exc)[:200]
                            row["failed"] += 1
                if j % 100 == 99:
                    print(panel, j + 1, flush=True)
            for i in ops:
                copies = (
                    2
                    if (panel, i) == ("primary", 150)
                    else 3
                    if (panel, i) == ("reserve", 58)
                    else 1
                )
                assert rows[i]["guards"] or rows[i]["failed"]
                assert rows[i]["passed"] + rows[i]["failed"] == copies * a.count
            results.extend(rows)
    assert info == runtime_info(torch)
    clean = sum(bool(r["passed"]) and not r["failed"] for r in results)
    bad = sum(r["failed"] for r in results)
    print(
        clean,
        "kernels passed",
        sum(r["passed"] for r in results),
        "launches passed",
        bad,
        "failures",
    )
    print(Counter(r["rejected"] for r in results if "rejected" in r).most_common(6))
    a.dest.parent.mkdir(exist_ok=True, parents=True)
    a.dest.write_text(
        json.dumps(
            dict(
                software=info,
                implicit_fallback=False,
                seed=a.seed,
                count=a.count,
                bundle=a.bundle,
                manifests=[LOCK, RESERVE],
                passed=clean,
                rows=results,
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    if bad or clean != 400:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
