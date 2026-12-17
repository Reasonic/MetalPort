"""Compare unchanged Transformers decoders with eager MPS logits and cache."""

import argparse
import json
import os
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import torch
import transformers as hf
from torch.nn import functional as F
from transformers import modeling_utils  # noqa: F401

import metalport
from benchmarks.cupy.run import reason
from metalport.benchmark import runtime_info
from metalport.compiler import use_compiler

ROOT = Path(".cache/frontier").resolve()


def make(name, backend):
    cls = getattr(hf, name + "ForCausalLM")
    cfg = getattr(hf, name + ("TextConfig" if name == "Gemma3" else "Config"))
    options = {
        "Qwen3Moe": dict(
            num_experts=4, num_experts_per_tok=2, moe_intermediate_size=64
        ),
        "Cohere2": dict(
            sliding_window=16, layer_types=["sliding_attention", "full_attention"]
        ),
        "SmolLM3": dict(no_rope_layer_interval=2),
        "Exaone4": dict(
            sliding_window=16, layer_types=["sliding_attention", "full_attention"]
        ),
        "Gemma2": dict(
            sliding_window=16, attn_logit_softcapping=1.25, query_pre_attn_scalar=32
        ),
        "Gemma3": dict(
            sliding_window=16, attn_logit_softcapping=1.25, query_pre_attn_scalar=32
        ),
        "Phi3": dict(sliding_window=16),
        "Mistral": dict(sliding_window=16),
    }.get(name, {})
    return cls(
        cfg(
            hidden_size=128,
            intermediate_size=256,
            num_attention_heads=4,
            num_key_value_heads=2,
            num_hidden_layers=2,
            vocab_size=1024,
            pad_token_id=0,
            bos_token_id=1,
            eos_token_id=2,
            attn_implementation=backend,
            head_dim=32,
            **options,
        )
    ).eval()


def run(name, compiled, mode):
    torch.manual_seed(234033)
    with (
        use_compiler() if compiled else nullcontext(),
        metalport.enable("mps", root=ROOT, placement=mode)
        if compiled
        else nullcontext() as state,
    ):
        # Some HF classes have no FlexAttention implementation. Keep the
        # native SDPA control visible and separate from compiler passes.
        cls = getattr(hf, name + "ForCausalLM")
        flex = compiled and getattr(cls, "_supports_flex_attn", False)
        native = compiled and not flex
        backend = "flex_attention" if flex else "sdpa" if native else "eager"
        net = make(name, backend).to("mps")
        if flex and net.config._attn_implementation != "metalport_flex_attention":
            raise RuntimeError("No compiled FlexAttention route")
        cache = None
        total = 0
        ys = []
        with (
            patch.object(
                F, "scaled_dot_product_attention", wraps=F.scaled_dot_product_attention
            )
            if native
            else nullcontext() as spy
        ):
            for size in [53, 7, 1]:
                ids = (
                    torch.arange(total, total + size, device="mps") * 13 + 3
                ) % net.config.vocab_size
                total += size
                out = net(
                    input_ids=torch.stack([ids, ids + 1]),
                    attention_mask=(
                        torch.arange(total, device="mps")[None]
                        >= torch.tensor([[0], [4]], device="mps")
                    ).long(),
                    past_key_values=cache,
                    use_cache=True,
                )
                cache = out.past_key_values
                assert cache.get_seq_length() == total
                ys.append(
                    torch.cat(
                        [out.logits[0], out.logits[1, 4 if total == 53 else 0 :]]
                    ).cpu()
                )
        if native:
            assert net.config._attn_implementation == "sdpa"
            assert spy.call_count == 3 * net.config.num_hidden_layers
        if flex:
            assert (
                state.counts["compiler/hf_flex"] == 3 * net.config.num_hidden_layers
            ), state.counts
        return ys, dict(
            backend=backend,
            native_calls=spy.call_count if native else 0,
            softcaps=state.counts["compiler/hf_flex_softcap"] if state else 0,
            windows=state.counts["compiler/hf_flex_window"] if state else 0,
            params=sum(p.numel() for p in net.parameters()),
            fused=state.counts["compiler/fx_attention"] if state else 0,
            fp32_mps=state.counts["compiler/hf_flex_fp32"] if state else 0,
            calls=state.counts["compiler/hf_flex"] if state else 0,
        )


@torch.inference_mode()
def check(name, mode):
    ref, _ = run(name, False, mode)
    got, data = run(name, True, mode)
    for a, b in zip(got, ref, strict=True):
        torch.testing.assert_close(a, b, rtol=5e-4, atol=2e-4)
        assert torch.equal(a.argmax(-1), b.argmax(-1))
    return dict(
        **data,
        max_logit_errors=[(x - y).abs().max().item() for x, y in zip(got, ref)],
        top1=sum(logits.size(0) for logits in got),
    )


FAMILIES = (
    "Llama",
    "Qwen2",
    "Qwen3",
    "Qwen3Moe",
    "Mistral",
    "Gemma",
    "Gemma2",
    "Gemma3",
    "Cohere",
    "Cohere2",
    "SmolLM3",
    "Olmo",
    "Olmo2",
    "Granite",
    "Phi3",
    "Exaone4",
    "Starcoder2",
    "Helium",
    "StableLm",
    "Persimmon",
)
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--mode", default="source", choices=["source", "dynamic"])
    args = parser.parse_args()
    if (
        not __debug__
        or os.getenv("PYTORCH_ENABLE_MPS_FALLBACK") != "0"
        or not torch.backends.mps.is_available()
    ):
        parser.error("Requires MPS, assertions and fallback disabled")
    args.dest.parent.mkdir(exist_ok=True, parents=True)
    ROOT.mkdir(exist_ok=True, parents=True)
    report = dict(
        software=runtime_info(torch),
        mode=args.mode,
        implicit_fallback=False,
        transformers=hf.__version__,
        rows=[],
    )
    for name in FAMILIES:
        try:
            row = dict(passed=True, **check(name, args.mode))
        except Exception as e:
            row = dict(passed=False, reason=reason(e))
        report["rows"].append(dict(name=name, **row))
        print(name, row.get("reason", "pass"), flush=True)
        args.dest.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
