"""Test interleaved blocks, packed reads and exception density."""

from functools import lru_cache

import torch
from storage import CODE
from sweep import HEADER, save


@lru_cache(None)
def get(strategy):
    src = CODE
    if strategy == "interleave":
        src = src.replace(
            "lo[i]=", "uint block=i/32*48, lane=i%32; lo[block+lane]="
        ).replace("hi[i]=", "reinterpret_cast<device ushort*>(lo)[block*2+64+lane]=")
        src = src.replace(
            "uint packed=hi[j];",
            "uint block=j/32*48; uint packed=reinterpret_cast<device const ushort*>(lo)[block*2+64+lane];",
        ).replace("uint4(lo[j])", "uint4(lo[block+lane])")
    if strategy == "shift":
        src = src.replace(
            "uint4 bits=uint4(lo[j]);", "uint4 bits=uint4(lo[j]);"
        ).replace(
            "float4 w=as_type<float4>(((bits & 128u)<<24)|(e<<23)|((bits&127u)<<16));",
            "float4 w=as_type<float4>(((bits & 128u)<<24)|(((e<<7)+(bits&127u))<<16));",
        )
    if strategy == "fixed":
        src = src.replace("i<width", "i<WIDTH").replace("row*width", "row*WIDTH")
    return src


def experiments(w, x):
    m, k = w.shape
    src = w.float()
    lo = torch.empty(m, k * 3 // 2, device="mps", dtype=torch.uint8)
    hi = torch.empty(m, k // 4, device="mps", dtype=torch.int16)
    for strategy in (
        "planes",
        "interleave",
        "shift",
        "fixed",
        "sparse_escape",
        "dense_escape",
    ):
        code = (
            HEADER
            + f"#define BASE {111 if strategy not in ('sparse_escape', 'dense_escape') else (115 if strategy == 'sparse_escape' else 86)}u\n#define UNROLL 4\n#define WIDTH {k // 4}\n"
            + get(strategy)
        )
        lib = torch.mps.compile_shader(code)
        lib.pack(w, lo, hi, threads=m * k // 4, group_size=128)

        def launch():
            y = x.new_empty(m)
            lib.project(lo, hi, src, x, y, k // 4, threads=m * 32, group_size=128)
            return y

        yield strategy, launch


if __name__ == "__main__":
    save(experiments)
