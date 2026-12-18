"""Exercise signed and unsigned packed byte dot products with int32 accumulators."""
import argparse
import json
import os
from pathlib import Path

import torch

import metalport
from metalport import cupy_ops as cp
from metalport.benchmark import runtime_info
from metalport.compiler import cuda, use_compiler


def program(unsigned=False, vector=False):
    t = "unsigned int" if unsigned else "int"
    a, b = "x[i]", "y[i]"
    if vector:
        v = "uchar4" if unsigned else "char4"
        a, b = (f"reinterpret_cast<const {v}*>({arg})[i]" for arg in ("x", "y"))
    return f'''extern "C" __global__ void packed(const {t} *x, const {t} *y,
                         const {t} *z, {t} *output, int n){{
        int i = threadIdx.x + blockIdx.x * blockDim.x;
        if (i < n) output[i] = __dp4a({a}, {b}, z[i]);
    }}'''


def fixture(n, seed, left, right):
    rng = torch.Generator().manual_seed(seed)
    data = torch.randint(-(2**31), 2**31, (3, n), dtype=torch.int32, generator=rng)
    if n >= 4:
        data[:, :4] = torch.tensor([
            [-1, -2139062144, 0x7f7f7f7f, 0x12345678],
            [-1, -2139062144, -1, 0x76543210],
            [2147483647, 2147483647, -2147483648, -1],
        ], dtype=torch.int32)
    x, y, z = data
    def bytes_of(t, unsigned):
        return t.view(torch.uint8 if unsigned else torch.int8).view(-1, 4).long()
    expected = ((bytes_of(x, left) * bytes_of(y, right)).sum(-1) + z.long()).int()
    return [a.to("mps") for a in (x, y, z)], expected


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("--ptx", type=Path, help="NVRTC outputs numbered 0–3 in scalar then vector order")
    p.add_argument("--count", type=int, default=64)
    a = p.parse_args()
    assert __debug__ and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "0" and a.count > 0
    torch.set_num_threads(1)
    results = []
    with use_compiler(), metalport.enable("mps"):
        for idx in range(4):
            unsigned, vector = bool(idx & 1), idx >= 2
            code = program(unsigned, vector)
            direct = cuda(code, "packed")
            routes = {"source": direct}
            if a.ptx:
                routes["ptx"] = cp.RawModule(path=str(a.ptx / f"{idx}.ptx")).get_function("packed")
            for route, op in routes.items():
                total = 0
                for j in range(a.count):
                    n = [1, 31, 32, 33, 257, 1025, 4097, 65535][j % 8]
                    inputs, ref = fixture(n, 776300+j, unsigned, unsigned)
                    dst = torch.full((n+2,), -77, dtype=torch.int32, device="mps")
                    args = [*inputs, dst[1:-1]]
                    grid = ((n+127)//128,)
                    if route == "source":
                        op.launch(grid, (128,), (*args, n), full=True)
                    else:
                        op(grid, (128,), (*map(cp.asarray, args), n))
                    assert torch.equal(dst[1:-1].cpu(), ref)
                    assert dst[0].item() == dst[-1].item() == -77
                    total += n
                results.append(dict(route=route, unsigned=unsigned, vector=vector, checked=total))
                print(results[-1], flush=True)
    a.dest.write_text(json.dumps(dict(software=runtime_info(torch), count=a.count,
                                      results=results), indent=2) + "\n")


if __name__ == "__main__":
    main()
