"""Compare unchanged Transformers decoders with eager MPS logits and cache."""

from common import mode, dest
import json

from pathlib import Path
from contextlib import nullcontext
import torch
import transformers as hf
from transformers import modeling_utils  # noqa: F401
import metalport
from metalport.compiler import use_compiler

ROOT = Path(".cache/round144").resolve()


def make(name, backend):
    cls = getattr(hf, name + "ForCausalLM")
    cfg = getattr(hf, name + "Config")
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
    }[name]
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


def run(name, compiled):
    torch.manual_seed(173)
    with (
        use_compiler() if compiled else nullcontext(),
        metalport.enable("mps", root=ROOT, placement=mode)
        if compiled
        else nullcontext() as state,
    ):
        net = make(name, "flex_attention" if compiled else "eager").to("mps")
        if compiled and net.config._attn_implementation != "metalport_flex_attention":
            raise RuntimeError("No compiled FlexAttention route")
        cache = None
        total = 0
        ys = []
        for size in [37, 5, 1]:
            ids = (
                torch.arange(total, total + size, device="mps") * 17 + 3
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
                    [out.logits[0], out.logits[1, 4 if total == 37 else 0 :]]
                ).cpu()
            )
        if compiled:
            assert (
                state.counts["compiler/hf_flex"] == 3 * net.config.num_hidden_layers
            ), state.counts
        return ys, dict(
            softcaps=state.counts["compiler/hf_flex_softcap"] if state else 0,
            windows=state.counts["compiler/hf_flex_window"] if state else 0,
            params=sum(p.numel() for p in net.parameters()),
            fused=state.counts["compiler/fx_attention"] if state else 0,
            fp32_mps=state.counts["compiler/hf_flex_fp32"] if state else 0,
            calls=state.counts["compiler/hf_flex"] if state else 0,
        )


@torch.inference_mode()
def check(name):
    ref, _ = run(name, False)
    got, data = run(name, True)
    for a, b in zip(got, ref, strict=True):
        torch.testing.assert_close(a, b, rtol=5e-4, atol=2e-4)
        assert torch.equal(a.argmax(-1), b.argmax(-1))
    return dict(
        **data,
        max_logit_errors=[(x - y).abs().max().item() for x, y in zip(got, ref)],
        top1=sum(logits.size(0) for logits in got),
    )


if __name__ == "__main__":
    for r, name in enumerate(("Cohere2", "SmolLM3", "Qwen3Moe", "Exaone4"), 170):
        result = check(name)
        row = dict(
            round=r,
            topic=name + " cached attention",
            suite="U07",
            mode=mode,
            rows=[result],
            counts={"compiler/hf_flex": result["calls"]},
        )
        (dest / f"{r}-{mode}.json").write_text(json.dumps(row, indent=2) + "\n")
        print(r, mode, name, result, flush=True)
