"""Check wrapping atomic tickets, including every returned word, against CPU."""

import argparse
from collections import Counter
import json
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
extern "C" __global__ void tickets(unsigned int* cells,unsigned int* result,unsigned limit,int banks){
    unsigned int i=blockDim.x*blockIdx.x+threadIdx.x;
    result[i]=atomicOP(cells+i%banks,limit);
}"""
PTX = """
.version 8.5
.target sm_89
.address_size 64
.visible .entry tickets(.param .u64 cells,.param .u64 dst,.param .u32 limit,.param .u32 banks)
{
.reg .b32 %r<10>;
.reg .b64 %rd<9>;
ld.param.u64 %rd1, [cells];
ld.param.u64 %rd2, [dst];
ld.param.u32 %r1, [limit];
ld.param.u32 %r2, [banks];
mov.u32 %r3, %tid.x;
mov.u32 %r4, %ntid.x;
mov.u32 %r5, %ctaid.x;
mad.lo.u32 %r6, %r4, %r5, %r3;
rem.u32 %r7, %r6, %r2;
cvta.to.global.u64 %rd3, %rd1;
cvta.to.global.u64 %rd4, %rd2;
mul.wide.u32 %rd5, %r7, 4;
mul.wide.u32 %rd6, %r6, 4;
add.s64 %rd7, %rd3, %rd5;
add.s64 %rd8, %rd4, %rd6;
atom.global.OP.u32 %r8, [%rd7], %r1;
st.global.u32 [%rd8], %r8;
ret;
}"""
HOST = """
__global__ void slots(const int *ids,unsigned int*out){
    int i=threadIdx.x;
    atomicOP(out+ids[i],7u);
}
torch::Tensor counts(torch::Tensor ids){
    auto out=torch::zeros_like(ids);
    slots<<<1,32>>>(ids.data_ptr<int>(),CAST);
    return out;
}"""


def signed(x):
    return (x + 2**31) % 2**32 - 2**31


def reference(method, old, limit, count):
    tickets = []
    for _ in range(count):
        tickets.append(signed(old))
        if method == "inc":
            old = 0 if old >= limit else old + 1
        else:
            old = limit if old == 0 or old > limit else old - 1
    return sorted(tickets), signed(old)


def extension(method, cast):
    return resolve(
        "torch::Tensor counts(torch::Tensor);",
        HOST.replace("OP", method.title()).replace("CAST", cast),
        ["counts"],
        {},
    ).counts


def check(method, seed, repeat):
    rng = random.Random(seed)
    source = SOURCE.replace("OP", method.title())
    raw = cuda(source, "tickets")
    ptx = compile_module(PTX.replace("OP", method))[1]
    wrap = cp.RawKernel(source, "tickets")
    functions = [
        extension(method, cast)
        for cast in (
            "(unsigned int*)out.data_ptr<int>()",
            "reinterpret_cast<unsigned int*>(out.data_ptr<int>())",
        )
    ]
    counts = Counter()
    for j in range(repeat):
        banks = rng.choice([1, 2, 3, 7, 16, 31])
        groups, threads = rng.choice([1, 2, 5, 16]), rng.choice([32, 64, 128])
        n = groups * threads
        limit = (0, 1, 7, 31, 255, 2**31 - 1, rng.randint(0, 2**31 - 1))[j % 7]
        start = [
            rng.choice([0, 1, limit, max(limit - 1, 0), limit + 1, 2**32 - 1])
            for _ in range(banks)
        ]
        refs = [
            reference(method, x, limit, len(range(i, n, banks)))
            for i, x in enumerate(start)
        ]

        def run(api, x, y):
            if api == "cupy":
                wrap(
                    (groups,), (threads,), (cp.asarray(x), cp.asarray(y), limit, banks)
                )
            else:
                api.launch((groups,), (threads,), (x, y, limit, banks))

        for name, api in (("cuda", raw), ("ptx", ptx), ("cupy", "cupy")):
            x = torch.tensor(list(map(signed, start)), dtype=torch.int32, device="mps")
            y = torch.full((n,), -29, dtype=torch.int32, device="mps")
            run(api, x, y)
            words = y.tolist()
            updated = x.tolist()
            for i, (tickets, value) in enumerate(refs):
                assert sorted(words[i::banks]) == tickets and updated[i] == value, (
                    name,
                    j,
                    i,
                )
            counts[name] += 1
            counts["tickets"] += n
            before = x.clone()
            y.fill_(13)
            try:
                run(api, x, y[:-1])
            except Unsupported:
                assert torch.equal(before, x) and torch.all(y == 13)
            else:
                raise AssertionError("A short output was accepted")
            counts["rollback"] += 1
        ids = [rng.randrange(banks) for _ in range(32)]
        t = torch.tensor(ids, device="mps", dtype=torch.int32)
        expected = [reference(method, 0, 7, ids.count(i))[1] for i in range(32)]
        for fn in functions:
            assert fn(t).tolist() == expected
            counts["extension"] += 1
        if j % 128 == 127:
            print(method, j + 1, dict(counts), flush=True)
    return dict(counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", default=20107300, type=int)
    parser.add_argument("--repeat", default=1024, type=int)
    a = parser.parse_args()
    if not __debug__ or a.repeat < 7 or os.getenv("PYTORCH_ENABLE_MPS_FALLBACK") != "0":
        parser.error(
            "Enable assertions, disable MPS fallback and request at least seven trials"
        )
    torch.set_num_threads(1)
    info = runtime_info(torch)
    with torch.inference_mode(), use_compiler(), metalport.enable("mps") as state:
        records = {method: check(method, a.seed, a.repeat) for method in ("inc", "dec")}
    print(records)
    assert runtime_info(torch) == info
    a.output.write_text(
        json.dumps(
            dict(
                software=info,
                implicit_fallback=False,
                seed=a.seed,
                repeat=a.repeat,
                records=records,
            ),
            indent=2,
        )
        + "\n"
    )
