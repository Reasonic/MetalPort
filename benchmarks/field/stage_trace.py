"""Measure Metal stage boundaries on fixed, locally generated Triton exports."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from metalport.compiler.session import TritonKernel


def summarize(lines, slots):
    rows = [list(map(int, line.split())) for line in lines]
    assert len(rows) == 10
    overlaps = []
    for i, (ring, j, a, b, c, d) in enumerate(rows):
        assert ring == slots and i == j and 0 < a < b <= c < d < 2**64 - 1
        if i >= slots:
            assert rows[i - slots][5] <= a, "stage recycled too early"
        spans = []
        for _, _, _, _, x, y in rows[:i]:
            if min(y, b) > max(x, a):
                spans.append((max(x, a), min(y, b)))
        # Count each interval once even if several compute encoders overlapped.
        end = a
        for left, right in sorted(spans):
            if right > max(end, left):
                overlaps.append(right - max(end, left))
            end = max(end, right)
    return dict(
        slots=slots,
        intervals_ns=[r[2:] for r in rows],
        overlap_ns=sum(overlaps),
        copy_ns=sum(r[3] - r[2] for r in rows),
        tiles=640,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("exports", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    if not __debug__:
        p.error("Assertions must be enabled")
    result = []
    with TemporaryDirectory() as tmp:
        tool = Path(tmp) / "trace"
        src = Path(__file__).parent / "tiles/stage_trace.mm"
        subprocess.run(
            [
                "xcrun",
                "clang++",
                "-std=c++17",
                "-O2",
                "-fobjc-arc",
                "-framework",
                "Metal",
                "-framework",
                "Foundation",
                str(src),
                "-o",
                str(tool),
            ],
            check=True,
        )
        for stage, digest in [
            (2, "1f30e41df1be6ede7149075a860ec708dd539561730e4b58b7bdcc61a28fdde3"),
            (3, "a3f2ad6797d4786d317db65ea2940da11758b13252108bbf55f7b49b9eeff636"),
        ]:
            raw = (args.exports / f"stage-{stage}.json").read_bytes()
            assert hashlib.sha256(raw).hexdigest() == digest
            kernel = TritonKernel(json.loads(raw)).kernel
            program = kernel.specialized(0)
            signature = program.split("kernel void mp_run(")[1].split("){")[0]
            assert kernel.warps == 1 and signature.startswith(
                "device const ushort *b0, constant int &n0, device const ushort *b1, constant int &n1, device uint *b2, constant int &n2, device atomic_uint *seen2, constant int &a3, device atomic_uint *errors, uint3 lane"
            )
            path = tool.with_suffix(".metal")
            path.write_text(program)
            lines = subprocess.check_output(
                [str(tool), str(path)], text=True, timeout=120
            ).splitlines()
            assert len(lines) == 60
            trials = [
                summarize(lines[k * 10 : k * 10 + 10], s)
                for k, s in enumerate([1, 2, 3, 3, 2, 1])
            ]
            assert not any(r["overlap_ns"] for r in trials if r["slots"] == 1)
            print(stage, [r["overlap_ns"] for r in trials])
            result.append(
                dict(
                    stages=stage,
                    sha256=digest,
                    shader=hashlib.sha256(program.encode()).hexdigest(),
                    trials=trials,
                )
            )
    args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
