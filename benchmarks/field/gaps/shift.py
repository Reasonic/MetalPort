"""Exercise real inline PTX emitted by the Linux Triton compiler."""

import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from metalport.compiler.jit import compile_triton
from metalport.runtime import session

from . import save

BODY = """import triton
import triton.language as tl
@triton.jit
def rotate(a,b,c,out):
    i=tl.arange(0,128)
    x=tl.load(a+i)
    y=tl.load(b+i)
    s=tl.load(c+i)
    z=tl.inline_asm_elementwise("shf.DIR.MODE.b32 $0, $1, $2, $3;", constraints="=r,r,r,r",args=[x,y,s],dtype=tl.int32,is_pure=True,pack=1)
    tl.store(out+i,z)
"""


def vectors():
    g = torch.Generator().manual_seed(731)
    return [
        torch.randint(-(2**31), 2**31, (128,), generator=g, dtype=torch.int32)
        for _ in range(2)
    ] + [torch.tensor([0, 1, 15, 31, 32, 33, 64, -1] * 16, dtype=torch.int32)]


def expected(args, d, mode):
    vals = []
    mask = 0xFFFFFFFF
    for lo, hi, s in zip(*(v.tolist() for v in args)):
        lo, hi, s = lo & mask, hi & mask, s & mask
        n = s % 32 if mode == "wrap" else min(s, 32)
        val = (
            ((hi << n) | (lo >> (32 - n)))
            if d == "l"
            else ((hi << (32 - n)) | (lo >> n))
        )
        vals.append(val & mask)
    return torch.tensor(vals, dtype=torch.int64).int()


@torch.inference_mode()
def main(output):
    rows = []
    args = vectors()
    with TemporaryDirectory() as td, session("mps") as r:
        path = Path(td) / "shift.py"
        for d in "lr":
            for mode in ("wrap", "clamp"):
                path.write_text(BODY.replace("DIR", d).replace("MODE", mode))
                fn = compile_triton(
                    path,
                    "rotate",
                    command=(sys.executable, "-m", "benchmarks.field.offline_triton"),
                )
                dst = torch.zeros(128, dtype=torch.int32, device="mps")
                fn[(1,)](*(a.to("mps") for a in args), dst)
                assert torch.equal(dst.cpu(), expected(args, d, mode))
                rows.append(dict(direction=d, mode=mode, exact=128))
    save(output, rows=rows, calls=dict(r))


if __name__ == "__main__":
    main(sys.argv[1])
