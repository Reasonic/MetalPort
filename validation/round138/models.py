"""Compare unchanged Transformers decoders with eager MPS logits and cache."""

import sys
import json
import traceback
from pathlib import Path
from contextlib import nullcontext
import torch
import transformers as hf
from transformers import modeling_utils  # noqa: F401
import metalport
from metalport.compiler import use_compiler

ROOT = Path(".cache/round138").resolve()


def make(name, backend):
    cls, cfg = (
        (hf.Gemma2ForCausalLM, hf.Gemma2Config)
        if name == "gemma2"
        else (hf.Gemma3ForCausalLM, hf.Gemma3TextConfig)
    )
    return cls(
        cfg(
            hidden_size=128,
            head_dim=32,
            intermediate_size=256,
            num_attention_heads=4,
            num_key_value_heads=2,
            num_hidden_layers=2,
            vocab_size=1024,
            sliding_window=16,
            attn_logit_softcapping=1.25,
            query_pre_attn_scalar=32,
            attn_implementation=backend,
        )
    ).eval()


def run(name, compiled):
    torch.manual_seed(138)
    with (
        use_compiler() if compiled else nullcontext(),
        metalport.enable("mps", root=ROOT) if compiled else nullcontext() as state,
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
    rows = {}
    for name in ("gemma2", "gemma3"):
        try:
            rows[name] = check(name)
        except Exception as exc:
            traceback.print_exc(limit=-5)
            rows[name] = dict(error=str(exc)[:250])
        print(name, rows[name])
    Path(sys.argv[1]).write_text(json.dumps(rows, indent=2) + "\n")
    if any("error" in v for v in rows.values()):
        sys.exit(1)
