"""Identify prefix copies by inspecting the actual tensors passed to the Metal launch."""

import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time
from unittest.mock import patch

import torch
import metalport
from metalport import infer_paged
from metalport.attention import flash_attn_with_kvcache
from metalport.benchmark import runtime_info
from metalport.compiler import use_compiler


def identity(t):
    return t.untyped_storage().data_ptr()


def measure(length):
    pages = length // 256
    # Offset views from separate allocations keep the same inputs valid in both builds.
    kc, vc = [
        torch.randn(pages + 1, 2, 256, 128).to("mps").transpose(1, 2) for _ in range(2)
    ]
    table = torch.arange(pages, -1, -1, device="mps", dtype=torch.int32)[None]
    q, k, v = [torch.randn(1, 1, h, 128).to("mps") for h in (8, 2, 2)]

    def run():
        return flash_attn_with_kvcache(
            q,
            kc,
            vc,
            k,
            v,
            cache_seqlens=length,
            block_table=table,
            causal=True,
            return_softmax_lse=True,
        )

    seen = []
    split = infer_paged._split

    def observe(lib, src, read, merge, rows, parts, d, *args, **kwargs):
        seen.append(
            dict(
                reuses_both=all(
                    identity(a) == identity(b) for a, b in zip(src[1:], (kc, vc))
                ),
                extra_kv_bytes=sum(
                    a.untyped_storage().nbytes()
                    for a, b in zip(src[1:], (kc, vc))
                    if identity(a) != identity(b)
                ),
                partial_bytes=min(rows, 4 * 1024**2 // (parts * (d + 3)))
                * parts
                * (d + 3)
                * 4,
            )
        )
        return split(lib, src, read, merge, rows, parts, d, *args, **kwargs)

    with patch.object(infer_paged, "_split", observe):
        out, lse = run()
    if len(seen) != 1:
        raise AssertionError(seen)
    digest = hashlib.sha256(
        out.cpu().numpy().tobytes() + lse.cpu().numpy().tobytes()
    ).hexdigest()
    for _ in range(3):
        run()
    torch.mps.synchronize()
    samples = []
    for _ in range(15):
        begin = time.perf_counter()
        run()
        torch.mps.synchronize()
        samples.append((time.perf_counter() - begin) * 1000)
    return dict(
        prefix=length,
        **seen[0],
        median_ms=statistics.median(samples),
        samples_ms=samples,
        output_sha256=digest,
    )


@torch.inference_mode()
def main():
    if os.getenv("PYTORCH_ENABLE_MPS_FALLBACK") != "0":
        raise ValueError("disable fallback")
    torch.manual_seed(134)
    with use_compiler(), metalport.enable("mps"):
        rows = [measure(n) for n in (4096, 8192, 16384, 32512)]
    for r in rows:
        print(r["prefix"], r["extra_kv_bytes"], r["median_ms"], r["output_sha256"][:8])
    Path(sys.argv[1]).write_text(
        json.dumps(dict(runtime=runtime_info(torch), seed=134, cases=rows), indent=2)
        + "\n"
    )


if __name__ == "__main__":
    main()
