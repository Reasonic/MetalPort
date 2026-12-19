"""MPS compatibility probes for indexed state, attention masks and CUDA integer math."""

import argparse
import json
import os
import re
from pathlib import Path

import numpy as np
import torch

import metalport
from metalport import cupy_ops as cp
from metalport.compiler import cuda, use_compiler
from metalport.compiler.attention import compile_attention
from metalport.graph import capture_dynamic
from metalport.runtime import Unsupported, session

UPDATES = "amax amin prod mean scatter_sum scatter_prod scatter_value fill_scalar fill_tensor masked_tensor diagonal unfold split sections unbind".split()


class Update(torch.nn.Module):
    def __init__(self, name):
        super().__init__()
        self.name = name

    def forward(self, bank, idx, x, query):
        name = self.name
        if name in ("amax", "amin", "prod", "mean"):
            bank.index_reduce_(-2, idx, x, name, include_self=name in ("prod", "amin"))
        elif name.startswith("scatter"):
            rows = idx[:, None].expand_as(x)
            if name == "scatter_value":
                bank.scatter_(0, rows, 2.0)
            else:
                bank.scatter_reduce_(0, rows, x, name.split("_")[1], include_self=False)
        elif name == "fill_scalar":
            bank.index_fill_(0, idx, -2.0)
        elif name == "fill_tensor":
            bank.index_fill_(0, idx, x[0, 0])
        elif name == "masked_tensor":
            bank.masked_fill_(bank < 0, x[0, 0])
        else:
            if name == "diagonal":
                dest = bank.diagonal(offset=-1)
            elif name == "unfold":
                dest = bank.unfold(0, 2, 3)
            elif name == "unbind":
                dest = bank.unbind(dim=1)[2]
            elif name == "split":
                dest = bank.split(3)[-1]
            else:
                dest = bank.split([1, 2, 5], dim=1)[1]
            dest.add_(x[0, 0])
        return bank.index_select(0, query), bank


@torch.inference_mode()
def state_test(name, seed):
    g = torch.Generator().manual_seed(seed)
    initial = torch.randn(10, 8, generator=g)
    ids = torch.tensor([3, 1, 3, 0, 6, 6, 3])
    x = torch.randn(7, 8, generator=g)
    q = torch.tensor([3, 0, 8])
    width = torch.export.Dim("width", min=1, max=7)
    model = Update(name).eval()
    with session("mps") as counts:
        for mode in ("journal", "staged"):
            bank = initial.to("mps")
            graph = capture_dynamic(
                model,
                (bank, ids[:3].to("mps"), x[:3].to("mps"), q.to("mps")),
                ({}, {0: width}, {0: width}, {}),
                mutable_inputs=(0,),
                state_mode=mode,
            )
            for n in (1, 7, 4):
                bank.copy_(initial)
                rows, src, query = [a.to("mps") for a in (ids[:n], x[:n], q)]
                try:
                    graph.replay(bank, rows, src, query + 10)
                except Unsupported as exc:
                    assert "index" in str(exc).lower(), str(exc)
                else:
                    raise AssertionError("invalid read accepted")
                assert torch.equal(bank.cpu(), initial)
                ref = model(initial.clone(), ids[:n], x[:n], q)
                out = graph.replay(bank, rows, src, query)
                torch.testing.assert_close(bank.cpu(), ref[1], atol=1e-6, rtol=1e-6)
                bank.zero_()
                for a, b in zip(out, ref, strict=True):
                    torch.testing.assert_close(a.cpu(), b, atol=1e-6, rtol=1e-6)
        assert counts["graph/journal_restore"] >= 3
    return dict(valid=6, rollback=6)


MASKS = {
    "and": lambda i, j: ((i - j) & 3) == 2,
    "or": lambda i, j: ((i | j) % 3) == 1,
    "xor": lambda i, j: (i ^ j) < 6,
    "not": lambda i, j: (~(i - j)) >= 2,
    "shift_left": lambda i, j: ((i - j) << 29) < 0,
    "shift_right": lambda i, j: ((i - j) >> 2) == -1,
    "parity": lambda i, j: (i < j) ^ (j % 2 == 0),
    "conjunction": lambda i, j: torch.logical_and(i - j, j % 3),
    "disjunction": lambda i, j: torch.logical_or(i == j, j < 3),
    "exclusive": lambda i, j: torch.logical_xor(i % 2, j % 3),
    "negation": lambda i, j: torch.logical_not((i - j) % 4),
    "floor": lambda i, j: torch.floor_divide(i - j, 3) == -1,
    "modulo": lambda i, j: torch.remainder(i - j, 5) == 4,
    "fmod": lambda i, j: torch.fmod(i - j, 5) == -1,
    "intersection": lambda i, j: torch.maximum(i, j) - torch.minimum(i, j) < 4,
    "select": lambda i, j: torch.where(i % 2 == 0, j < i, j >= i),
}


@torch.inference_mode()
def mask_test(name, seed):
    def mask(b, h, i, j):
        return MASKS[name](i, j) | (j == 0)

    g = torch.Generator().manual_seed(seed)
    q, k, v = [
        torch.randn(s, generator=g)
        for s in [(2, 4, 9, 8), (2, 2, 19, 8), (2, 2, 19, 8)]
    ]
    i, j = torch.meshgrid(
        torch.arange(9, dtype=torch.int32),
        torch.arange(19, dtype=torch.int32),
        indexing="ij",
    )
    keep = mask(0, 0, i, j)
    assert 9 < keep.sum() < keep.numel()
    score = q.double() @ k.double().repeat_interleave(2, 1).transpose(-2, -1) * 0.25
    probabilities = score.masked_fill(~keep, -torch.inf).softmax(-1)
    ref = probabilities @ v.double().repeat_interleave(2, 1)
    with session("mps"):
        out = (
            compile_attention(None, mask)(
                q.to("mps"), k.to("mps"), v.to("mps"), scale=0.25
            )
            .cpu()
            .double()
        )
    torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)
    return dict(max_abs=float((out - ref).abs().max()), pairs=keep.numel())


INTRINSICS = """__mulhi __mul24 __umul24 __sad __usad __hadd __uhadd __rhadd __urhadd
__funnelshift_l __funnelshift_lc __funnelshift_r __funnelshift_rc
__float2uint_rn __float2uint_rd __float2uint_ru __float2uint_rz __int2float_rn __uint2float_rn""".split()


def oracle(name, a, b, c):
    # Evaluate as unbounded Python integers, then keep the requested 32 bits.
    mask = 2**32 - 1
    if name.startswith("__float2uint"):
        return int(
            {"rn": round, "rd": np.floor, "ru": np.ceil, "rz": int}[name[-2:]](a)
        )
    if name.startswith("__u") or "funnelshift" in name:
        a, b = a & mask, b & mask
    if "2float" in name:
        return np.float32(a).view(np.uint32).item()
    if "mul" in name:
        return (a * b) >> (32 if name == "__mulhi" else 0)
    if "sad" in name:
        return abs(a - b) + c
    if "hadd" in name:
        return (a + b + int("rhadd" in name)) // 2
    assert name.startswith("__funnelshift")
    shift = min(c & mask, 32) if name.endswith("c") else c & 31
    bits = (b << 32) | a
    return bits >> shift if "_r" in name else (bits << shift) >> 32


@torch.inference_mode()
def device_math(name, seed):
    g = np.random.default_rng(seed)
    n = 263
    x, y, z = g.integers(-(2**31), 2**31, (3, n), dtype=np.int32)
    edges = [0, 1, -1, 2**31 - 1, -(2**31), 2**24 + 1, 2**24 + 3, -(2**24) - 1]
    x[:64] = np.repeat(edges, 8)
    y[:64] = np.tile(edges, 8)
    z[:64] = np.tile([0, 1, 30, 31, 32, 33, 63, -1], 8)
    if name == "__mul24":
        x, y = (x << 8) >> 8, (y << 8) >> 8
    if name == "__umul24":
        x, y = x & 0xFFFFFF, y & 0xFFFFFF
    arg = "a[i],b[i]"
    dtype = "int"
    if "sad" in name or "funnelshift" in name:
        arg += ",c[i]"
    if name.startswith("__float2uint"):
        x = (g.random(n) * 10000).astype(np.float32)
        x[:8] = [0, 0.5, 1.5, 2.5, 3.5, 0.25, 65535.75, 2**32 - 256]
        dtype = "float"
        arg = "a[i]"
    call = f"{name}({arg})"
    if "2float" in name:
        call = f"__float_as_int({name}(a[i]))"
    ref = np.array(
        [
            oracle(name, a, b, c) & 0xFFFFFFFF
            for a, b, c in zip(x.tolist(), y.tolist(), z.tolist(), strict=True)
        ],
        dtype=np.uint32,
    ).view(np.int32)
    source = f"""
    extern "C" __global__ void probe(const {dtype}* a, const int* b, const int* c, int* out, int n){{
        int i=blockIdx.x*blockDim.x+threadIdx.x;
        if(i<n) out[i]=(int){call};
    }}
    """
    kernel = cuda(source, "probe")
    tensors = [torch.from_numpy(t).to("mps") for t in (x, y, z)]
    out = torch.from_numpy(~ref).to("mps")
    kernel.launch((3,), (128,), (*tensors, out, n), full=True)
    np.testing.assert_array_equal(out.cpu().numpy(), ref)
    with use_compiler(), metalport.enable("mps") as state:
        buffers = [cp.asarray(t) for t in (x, y, z, ~ref)]
        cp.RawModule(code=source).get_function("probe")(
            (5,), (64,), (*buffers, np.int32(n))
        )
        np.testing.assert_array_equal(buffers[-1].get(), ref)
        assert state.counts["compiler/llvm_metal"] >= 1
    return dict(exact=n, launches=2)


CASES = [
    f"{kind}/{case}"
    for kind, seq in (("state", UPDATES), ("mask", MASKS), ("cuda", INTRINSICS))
    for case in seq
]


def run(case, seed):
    kind, name = case.split("/")
    if kind == "cuda":
        return device_math(name, seed)
    return (state_test if kind == "state" else mask_test)(name, seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", type=int, default=491823)
    parser.add_argument("--only", choices=CASES)
    parser.add_argument(
        "--survey",
        action="store_true",
        help="Record rejected capabilities on the baseline",
    )
    args = parser.parse_args()
    if (
        not __debug__
        or not torch.backends.mps.is_available()
        or os.getenv("PYTORCH_ENABLE_MPS_FALLBACK", "0") != "0"
    ):
        raise RuntimeError("Requires MPS, assertions and disabled implicit fallback")
    report = dict(torch=torch.__version__, seed=args.seed, results={})
    for case in [args.only] if args.only else CASES:
        try:
            info = run(case, args.seed)
        except Unsupported as exc:
            if not args.survey:
                raise
            info = dict(
                rejected=re.sub(r" at 0x[0-9a-fA-F]+", "", str(exc).splitlines()[0])[
                    :150
                ]
            )
        report["results"][case] = info
        print(case, info, flush=True)
    with args.out.open("x") as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write("\n")


if __name__ == "__main__":
    main()
