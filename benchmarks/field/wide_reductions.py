"""Compare 64-bit source and PTX reductions with a Python integer reference."""

import argparse
from collections import Counter
import json
import operator
import os
from pathlib import Path
import random

import torch

import metalport
from metalport import cupy_ops as cp
from metalport.benchmark import runtime_info
from metalport.compiler import cuda, use_compiler
from metalport.compiler.extension import resolve
from metalport.compiler.ptx import compile_module
from metalport.runtime import Unsupported

SOURCE = """
extern "C" __global__ void reduce64(unsigned long long* out,const unsigned long long* src, int count){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 atomicOP(out+i%count, src[i]);
}"""
PTX = """
.version 8.5
.target sm_89
.address_size 64
.visible .entry reduce64(.param .u64 dst, .param .u64 src, .param .u32 banks)
{
.reg .b32 %r<8>;
.reg .b64 %rd<12>;
ld.param.u64 %rd1, [dst];
ld.param.u64 %rd2, [src];
ld.param.u32 %r1, [banks];
mov.u32 %r3, %tid.x;
mov.u32 %r4, %ntid.x;
mov.u32 %r5, %ctaid.x;
mad.lo.u32 %r6, %r4, %r5, %r3;
rem.u32 %r7, %r6, %r1;
cvta.to.global.u64 %rd3, %rd1;
cvta.to.global.u64 %rd4, %rd2;
mul.wide.u32 %rd5, %r7, 8;
mul.wide.u32 %rd6, %r6, 8;
add.s64 %rd7, %rd3, %rd5;
add.s64 %rd8, %rd4, %rd6;
ld.global.u64 %rd9, [%rd8];
red.global.OP.b64 [%rd7], %rd9;
ret;
}"""
HOST = """
torch::Tensor apply64(torch::Tensor x){
  auto out=torch::zeros_like(x);
  INIT
  reduce64<<<1,32>>>(CAST(out.data_ptr<long long>()),CAST(x.data_ptr<long long>()),4);
  return out;
}"""
SHARED = """
extern "C" __global__ void reduce64(unsigned long long* out, const unsigned long long* src, int count){
  __shared__ unsigned long long bins[32];
  int t=threadIdx.x, i=blockIdx.x*blockDim.x+t;
  if(t<count)bins[t]=INITIAL;
  __syncthreads();
  atomicOP(bins+t%count,src[i]);
  __syncthreads();
  if(t<count)out[blockIdx.x*count+t]=bins[t];
}
"""
OPS = {
    "add": operator.add,
    "or": operator.or_,
    "and": operator.and_,
    "xor": operator.xor,
}
CASTS = ("(unsigned long long*)", "reinterpret_cast<unsigned long long*>")


def extension(op, cast):
    return resolve(
        "torch::Tensor apply64(torch::Tensor);",
        SOURCE.replace("OP", op.title())
        + HOST.replace("CAST", cast).replace(
            "INIT", "out.fill_(-1);" if op == "and" else ""
        ),
        ["apply64"],
        {},
    ).apply64


def ptx(op, result):
    suffix = "u64" if op == "add" else "b64"
    text = PTX.replace("OP.b64", op + "." + suffix)
    if result:
        text = text.replace("red.global", "atom.global").replace(
            " [%rd7],", " %rd10, [%rd7],"
        )
    return text


def signed(bits):
    return ((bits + 2**63) % 2**64) - 2**63


def reference(op, initial, data, banks):
    result = list(initial)
    for i, x in enumerate(data):
        j = i % banks
        result[j] = signed(OPS[op](result[j], x))
    return result


def check(op, repeat, seed):
    rng = random.Random(seed)
    source = SOURCE.replace("OP", op.title())
    shared = SHARED.replace("OP", op.title()).replace(
        "INITIAL", "~0ULL" if op == "and" else "0ULL"
    )
    kernels = {
        "cuda": cuda(source, "reduce64"),
        "shared": cuda(shared, "reduce64"),
        "atom": compile_module(ptx(op, True))[1],
        "red": compile_module(ptx(op, False))[1],
    }
    cupy = cp.RawKernel(source, "reduce64")
    wrappers = [extension(op, cast) for cast in CASTS]
    counts = Counter()
    for i in range(repeat):
        threads = (32, 64, 128, 256)[i % 4]
        blocks = (1, 3, 7)[i % 3]
        banks = (1, 2, 3, 5, 13, 23, 31, 32)[i % 8]

        # Sparse masks exercise both halves without saturating immediately.
        def element():
            if op == "add":
                return signed(
                    rng.choice((rng.getrandbits(64), 0xFFFFFFFF, 1, 2**63 - 1))
                )
            x = 1 << rng.randrange(64) if i % 3 else rng.getrandbits(64)
            return signed(~x if op == "and" else x)

        host = [element() for _ in range(threads * blocks)]
        init = [element() for _ in range(banks)]
        expected = reference(op, init, host, banks)
        initial = [-1 if op == "and" else 0] * banks
        per_block = []
        for j in range(blocks):
            per_block.extend(
                reference(op, initial, host[threads * j : threads * (j + 1)], banks)
            )
        src = torch.tensor(host, device="mps", dtype=torch.int64)

        def launch(name, dst, data):
            args = (dst, data, banks)
            if name == "cupy":
                cupy((blocks,), (threads,), (cp.asarray(dst), cp.asarray(data), banks))
            else:
                kernels[name].launch((blocks,), (threads,), args)

        for name in (*kernels, "cupy"):
            start, gold = (
                (init * blocks, per_block) if name == "shared" else (init, expected)
            )
            dst = torch.tensor(start, device="mps", dtype=torch.int64)
            launch(name, dst, src)
            assert dst.tolist() == gold, (op, name, i, dst.tolist(), gold)
            counts[name] += 1
            counts["updates"] += len(host)
            dst.fill_(0x102030405060708)
            before = dst.clone()
            try:
                launch(name, dst, src[:-1])
            except Unsupported:
                assert torch.equal(dst, before)
                counts["rollback"] += 1
            else:
                raise AssertionError((name, "short source accepted"))
        x = src[:32].clone()
        for j, wrapper in enumerate(wrappers):
            # AND starts with all bits set. The other 28 cells are canaries.
            result = wrapper(x)
            assert result.tolist() == reference(
                op, [-1 if op == "and" else 0] * 32, host[:32], 4
            )
            counts[f"wrapper{j}"] += 1
            counts["updates"] += 32
        assert x.tolist() == host[:32] and src.tolist() == host
    return dict(counts)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--repeat", type=int, default=96)
    parser.add_argument("--seed", type=int, default=403199)
    args = parser.parse_args()
    if not (
        __debug__
        and torch.backends.mps.is_available()
        and args.repeat >= 1
        and os.getenv("PYTORCH_ENABLE_MPS_FALLBACK") == "0"
    ):
        parser.error("Use MPS without fallback, assertions enabled, positive repeat")
    torch.set_num_threads(1)
    records = {}
    with use_compiler(), metalport.enable("mps"):
        for op in OPS:
            records[op] = check(op, args.repeat, args.seed)
            print(op, records[op], flush=True)
    data = dict(
        software=runtime_info(torch),
        seed=args.seed,
        repeat=args.repeat,
        implicit_fallback=False,
        records=records,
    )
    with args.output.open("x") as f:
        json.dump(data, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
