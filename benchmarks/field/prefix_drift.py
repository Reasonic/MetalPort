"""Separate dynamic full-prefix replay error from incremental FP32 cache drift."""

import argparse
import hashlib
import json
import os
from pathlib import Path

from tokenizers import Tokenizer
import torch
from torch.export import Dim
import transformers

from metalport.benchmark import runtime_info
from metalport.graph import capture_dynamic
from .cache_decode import Decoder, causal_mask, compare, load
from .graph_generate import LIMITS, PROMPTS


class FullPrefix(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, tokens):
        return self.model(input_ids=tokens, use_cache=False, return_dict=True).logits[
            :, -1
        ]


def projection_probe(layer, prefix, step):
    """Replay only the last QKV projection, controlling input rows separately."""
    x, y = prefix
    one, current = step
    assert x.shape[1] > 1 and one.shape[1] == 1
    last = x[:, -1:].clone()
    target = y[:, -1:]
    padded = torch.nn.functional.pad(last, (0, 0, x.size(1) - 1, 0))
    alone = layer(last)
    aligned = layer(padded)[:, -1:]
    return {
        "rows": x.size(1),
        "input_exact": torch.equal(last, one),
        "one_reproduces_cached": torch.equal(current, alone),
        "one_error": compare(alone, target),
        "aligned_error": compare(aligned, target),
    }


def trace_first_step(model, full, decoder, history, tokens, previous):
    """Compare equal prefixes, capturing only the first block's QKV projection."""
    if model.config.model_type == "gpt_neox":
        projection = model.gpt_neox.layers[0].attention.query_key_value
    else:
        assert model.config.model_type == "gpt2"
        projection = model.transformer.h[0].attn.c_attn
    outputs = []

    def observe(module, args, output):
        outputs.append((args[0].clone(), output.clone()))

    end = history.size(1)
    idx = torch.arange(end, device="mps")
    fresh = torch.zeros_like(previous)
    mask = causal_mask(idx, 1, end, torch.float32)
    handle = projection.register_forward_hook(observe)
    try:
        full(history)
        decoder(tokens, idx[-1:], mask[:, :, -1:], previous.clone())
    finally:
        handle.remove()
    probe = projection_probe(projection, *outputs)
    decoder(history, idx, mask, fresh)
    # Count layers whose old keys/values change when the same tokens are
    # recomputed with one extra (causally masked) token in the sequence.
    old = previous[..., : end - 1, :]
    recomputed = fresh[..., : end - 1, :]
    changed = (old != recomputed).flatten(1).any(1).cpu().tolist()
    probe["changed_prior_layers"] = [i for i, diff in enumerate(changed) if diff]
    return probe


@torch.inference_mode()
def run(root, name, steps, impl):
    model = load(root / name, name, torch.float32, impl)
    cfg = model.config
    tokenizer = Tokenizer.from_file(str(root / name / "tokenizer.json"))
    full = FullPrefix(model).eval()
    decoder = Decoder(model, 128, False, live=True).eval()
    example = torch.tensor(tokenizer.encode(PROMPTS[0]).ids, device="mps")[None]
    graph = capture_dynamic(
        full, (example,), ({1: Dim("prefix", min=3, max=128)},), fuse_attention="auto"
    )
    rows = []
    for i, prompt in enumerate(PROMPTS):
        tokens = torch.tensor(tokenizer.encode(prompt).ids, device="mps")[None]
        history = tokens
        assert 3 <= tokens.size(1) <= 128 - steps
        bank = torch.zeros(
            cfg.num_hidden_layers,
            2,
            1,
            cfg.num_attention_heads,
            129,
            cfg.hidden_size // cfg.num_attention_heads,
            device="mps",
        )
        replay_exact = cache_exact = cache_choices = 0
        worst = 0.0
        choices = []
        for step in range(steps + 1):
            if step == 1:
                probe = trace_first_step(model, full, decoder, history, tokens, bank)
            n = history.size(1)
            idx = torch.arange(n - tokens.size(1), n, device="mps")
            mask = causal_mask(idx, 1, n, torch.float32)
            ref = full(history)
            replay = graph.replay(history)
            cached = decoder(tokens, idx, mask, bank)[0][:, -1]
            assert torch.isfinite(ref).all() and torch.isfinite(cached).all()
            replay_exact += int(torch.equal(replay, ref))
            cache_exact += int(torch.equal(cached, ref))
            worst = max(worst, compare(cached, ref))
            tokens = ref.argmax(-1, keepdim=True)
            choices.append(int(tokens.item()))
            cache_choices += int(cached.argmax(-1, keepdim=True).equal(tokens))
            history = torch.cat((history, tokens), dim=1)
        rows.append(
            dict(
                prompt=i,
                steps=len(choices),
                exact=replay_exact,
                cache_exact=cache_exact,
                cache_choices=cache_choices,
                cache_relative_l2=worst,
                cache_pass=worst < LIMITS[torch.float32]
                and cache_choices == len(choices),
                probe=probe,
                token_sha256=hashlib.sha256(json.dumps(choices).encode()).hexdigest(),
            )
        )
        print(name, impl, i, replay_exact, cache_choices, worst, flush=True)
    return dict(
        model=name,
        impl=cfg._attn_implementation,
        fusions=graph.fusions,
        native_sdpa_sites=graph.native_sdpa_sites,
        replays=graph.replays,
        rows=rows,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--impl", choices=("auto", "eager"), default="auto")
    args = parser.parse_args()
    if (
        not __debug__
        or not torch.backends.mps.is_available()
        or os.getenv("PYTORCH_ENABLE_MPS_FALLBACK", "0") != "0"
        or not 1 <= args.steps <= 96
    ):
        parser.error("Requires MPS, assertions, no implicit fallback and 1–96 steps")
    torch.set_num_threads(1)
    records = []
    for model in ("pythia", "gpt"):
        records.append(run(args.root, model, args.steps, args.impl))
        torch.mps.empty_cache()
    data = dict(
        software=runtime_info(torch),
        transformers=transformers.__version__,
        implicit_fallback=False,
        impl=args.impl,
        steps=args.steps,
        runs=records,
    )
    with args.output.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")
    if any(row["exact"] != row["steps"] for model in records for row in model["rows"]):
        raise SystemExit("Full-prefix replay differs from eager full-prefix evaluation")


if __name__ == "__main__":
    main()
