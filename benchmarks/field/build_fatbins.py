"""Offline fixture producer for the binary benchmark. Requires CUDA 12.6 tools only here."""

import argparse
import hashlib
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path


def literal(i):
    return 0x100000 + 7919 * i


def synthetic(i, arch=89):
    """An independent immediate store probe for each round."""
    args = [".param .u64 dest", ".param .u32 count"]
    if i % 2:
        args.reverse()
    return f""".version 8.5
.target sm_{arch}
.address_size 64
.visible .entry probe{i}({", ".join(args)})
{{
.reg .pred %p<2>;
.reg .b32 %r<6>;
.reg .b64 %rd<5>;
ld.param.u64 %rd1, [dest];
ld.param.u32 %r1, [count];
mov.u32 %r2, %ctaid.x;
mov.u32 %r3, %ntid.x;
mov.u32 %r4, %tid.x;
mad.lo.s32 %r5, %r2, %r3, %r4;
setp.ge.{"u" if i % 4 < 2 else "s"}32 %p1, %r5, %r1;
@%p1 bra done;
mul.wide.s32 %rd2, %r5, 4;
add.s64 %rd3, %rd1, %rd2;
st.global.u32 [%rd3], {literal(i)};
done:
ret;
}}
"""


def build(source, arch=89, machine_only=False):
    dest = Path(source.parent.name) / source.stem
    cubin = dest.with_suffix(".cubin")
    subprocess.run(["ptxas", f"-arch=sm_{arch}", "-o", cubin, source], check=True)
    if source.parent.name == "probes":
        # The immediate mutation experiment uses only standalone code.
        return str(dest)
    ptx = f"--image=profile=compute_{arch},file={source}"
    native = f"--image=profile=sm_{arch},file={cubin}"
    for mode, options in [
        ("mixed", [ptx, native]),
        ("plain", ["--compress=false", native, ptx]),
        ("native", [native]),
        ("packed", ["--compress-all", native, ptx]),
    ]:
        if machine_only and mode != "native":
            continue
        subprocess.run(
            ["fatbinary", "-64", f"--create={dest}.{mode}.fatbin", *options], check=True
        )
    return str(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("--arch", type=int, default=89)
    parser.add_argument("--machine-only", action="store_true")
    args = parser.parse_args()
    paths = []
    if not __debug__:
        parser.error("Run with assertions enabled")
    for panel in ("primary", "reserve"):
        Path(panel).mkdir(exist_ok=True)
        rows = json.loads((args.inputs / f"{panel}.json").read_bytes())["rows"]
        assert len(rows) == 200
        for i, row in enumerate(rows):
            source = args.inputs / panel / f"{i}.ptx"
            assert row["id"] == i and row["arch"] == args.arch
            assert hashlib.sha256(source.read_bytes()).hexdigest() == row["ptx"]
            paths.append(source)
    Path("probes").mkdir(exist_ok=True)
    for i in range(50):
        path = Path("probes") / f"{i}.ptx"
        path.write_text(synthetic(i, args.arch))
        paths.append(path)
    with ThreadPoolExecutor(max_workers=4) as pool:
        compile_one = partial(build, arch=args.arch, machine_only=args.machine_only)
        for i, path in enumerate(pool.map(compile_one, paths), 1):
            if i % 20 == 0:
                print(i, path, flush=True)
