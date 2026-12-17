"""Reproduce limits outside the reviewed U01/U03 execution profiles."""

import argparse
import json
import os
from pathlib import Path

import torch
from torch.nn import functional as F

import metalport
from benchmarks.frontier.fetch import CUDA, kernels
from metalport.benchmark import runtime_info
from metalport.compiler import use_compiler
from metalport.extension_ops import load_inline
from metalport.runtime import Unsupported


def binding(case):
    cfg = case["options"]
    (name,) = cfg["functions"]
    return getattr(
        load_inline(cpp_sources=case["cpp"], cuda_sources=case["src"], **cfg), name
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    if (
        not __debug__
        or os.getenv("PYTORCH_ENABLE_MPS_FALLBACK") != "0"
        or not torch.backends.mps.is_available()
    ):
        p.error("Requires MPS with assertions and no fallback")
    items = list(kernels())
    with torch.inference_mode(), use_compiler(), metalport.enable("mps") as state:
        x = torch.ones(1, 1, 3, 1)
        w = torch.ones(1, 1, 1, 1)
        stride = (2, 1)
        zero = (0, 0)
        op = binding(items[0])
        start = state.counts["compiler/llvm_metal"]
        result = op(x.to("mps"), w.to("mps"), stride, zero, zero, (1, 1), 1).cpu()
        assert state.counts["compiler/llvm_metal"] == start + 1
        gold = F.conv_transpose2d(x, w, stride=stride)
        # With a 1x1 filter, the CUDA indexing rule simply repeats a
        # row via integer division. PyTorch instead inserts zeroes.
        literal = x[:, :, torch.arange(5) // 2]
        torch.testing.assert_close(result, literal)
        assert not torch.equal(result, gold)
        data = dict(
            software=runtime_info(torch),
            manifest=CUDA,
            implicit_fallback=False,
            stride=dict(
                id=0,
                output=result.flatten().tolist(),
                reference=gold.flatten().tolist(),
                source_indices=[0, 0, 1, 1, 2],
            ),
        )
        op = binding(items[26])
        vec = torch.ones(257, device="mps")
        try:
            op(vec)
        except Unsupported as e:
            assert "Metal launch rejected" in str(e)
            data["reduction"] = dict(
                id=26, elements=257, blocks=2, rejected=True, reason=str(e)
            )
        else:
            raise AssertionError("Multi-block read was accepted")
        assert torch.equal(vec.cpu(), torch.ones(257))
    args.dest.parent.mkdir(parents=True, exist_ok=True)
    args.dest.write_text(json.dumps(data, indent=2) + "\n")
    print(data["stride"], data["reduction"])
