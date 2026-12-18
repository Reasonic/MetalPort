"""Exercise upstream FlashAttention MHA without editing its source."""

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import sys
from types import ModuleType
import torch
from safetensors import safe_open
import metalport
from metalport.benchmark import runtime_info
from metalport.compat import LocalSource
from metalport.compiler import use_compiler

SOURCES = {
    "mha.py": "881de9d2e0d6cb1ac406e2d138eaeb62f7193f42055bbfa5d302b2671b638305",
    "flash_attn/utils/distributed.py": "aa17326d15edb25b2cb95f4b61a432dfb85a3da3ed925338614303c7d52f9e74",
}


@contextmanager
def load(folder, placement):
    # The two modules are from Dao-AILab/flash-attention v2.8.3.
    with (
        use_compiler(),
        metalport.enable("mps", root=folder, placement=placement) as state,
    ):
        for path, digest in SOURCES.items():
            if hashlib.sha256((folder / path).read_bytes()).hexdigest() != digest:
                raise ValueError("Upstream source mismatch")
        names = ["flash_attn.utils.distributed", "upstream_mha"]
        if any(name in sys.modules for name in names):
            raise RuntimeError("Use a fresh Python process")
        try:
            for name, file in zip(names, reversed(SOURCES)):
                path = folder / file
                mod = ModuleType(name)
                mod.__file__ = str(path)
                sys.modules[name] = mod
                LocalSource(name, path, state).exec_module(mod)
            yield mod, state
        finally:
            for name in names:
                sys.modules.pop(name, None)


def relative(out, target):
    return float((out.float() - target).norm() / target.norm())


def projections(weights, layer, dtype):
    params = {}
    for source, dest in (("c_attn", "Wqkv"), ("c_proj", "out_proj")):
        for key in ("weight", "bias"):
            t = weights.get_tensor(f"transformer.h.{layer}.attn.{source}.{key}")
            params[f"{dest}.{key}"] = (t.T if key == "weight" else t).to(dtype)
    return params


def evaluate(mod, weights, dtype, dynamic=False):
    def make(flash):
        return mod.MHA(
            768,
            12,
            causal=True,
            use_flash_attn=flash,
            device="mps",
            dtype=dtype if flash else torch.float32,
        ).eval()

    control, trial = make(False), make(True)
    torch.manual_seed(712)
    x = torch.randn(2, 31, 768).to("mps", dtype)
    lengths = torch.tensor([0, 11, 42], device="mps", dtype=torch.int32)
    flat = torch.cat([x[0, :11], x[1]])
    errors = []
    dynamic_errors = []
    if dynamic:
        from metalport.graph import capture_dynamic
        from torch.export import Dim

        dims = ({0: Dim("batch", min=1, max=3), 1: Dim("tokens", min=3, max=160)},)
        graph = capture_dynamic(trial, (x,), dims, fuse_attention=True)
        assert graph.fusions == 1
    for i in range(6):
        params = projections(weights, i, dtype)
        for net in (control, trial):
            net.load_state_dict(params)
        if dynamic:
            # The same graph must also observe a different projection at each call.
            shifted = torch.randn(1 + i % 3, (5, 17, 39, 128, 131, 160)[i], 768).to(
                "mps", dtype
            )
            dynamic_errors.append(
                relative(graph.replay(shifted), control(shifted.float()))
            )
        ref = control(x.float())
        errors.append(relative(trial(x), ref))
        expected = torch.cat([ref[0, :11], ref[1]])
        errors.append(
            relative(trial(flat, cu_seqlens=lengths, max_seqlen=31), expected)
        )
    q = torch.randn(2, 11, 8, 64).to("mps", dtype)
    kv = torch.randn(2, 23, 2, 2, 64).to("mps", dtype)
    actual = mod.FlashCrossAttention(causal=True, window_size=(5, 0)).eval()(q, kv)
    k, v = [t.float().transpose(1, 2).repeat_interleave(4, 1) for t in kv.unbind(2)]
    delta = torch.arange(23) - torch.arange(11)[:, None] - 12
    expected = torch.nn.functional.scaled_dot_product_attention(
        q.float().transpose(1, 2),
        k,
        v,
        attn_mask=((delta >= -5) & (delta <= 0)).to("mps"),
    )
    cross = relative(actual, expected.transpose(1, 2))
    limit = 0.002 if dtype == torch.float16 else 0.012
    return dict(
        dtype=str(dtype),
        dense=errors[::2],
        ragged=errors[1::2],
        cross=cross,
        limit=limit,
        dynamic_errors=dynamic_errors,
        passed=all(e <= limit for e in [*errors, *dynamic_errors, cross]),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("--dynamic", action="store_true")
    a = p.parse_args()
    assert __debug__ and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "0"
    report = dict(runtime=runtime_info(torch), sources=SOURCES, trials=[])
    with (
        torch.inference_mode(),
        safe_open(a.root / "gpt/model.safetensors", framework="pt") as weights,
    ):
        for mode in ("source", "dynamic"):
            with load((a.root / "upstream").resolve(), mode) as (mod, state):
                for dtype in (torch.float16, torch.bfloat16):
                    before = state.counts["compiler/fused_region"]
                    result = evaluate(mod, weights, dtype, a.dynamic)
                    if a.dynamic:
                        calls = state.counts["compiler/fused_region"] - before
                        assert calls == 6, calls
                        result["fused_calls"] = calls
                    report["trials"].append(dict(placement=mode, **result))
                    print(mode, dtype, result["passed"], flush=True)
    a.dest.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    assert all(t["passed"] for t in report["trials"])


if __name__ == "__main__":
    main()
