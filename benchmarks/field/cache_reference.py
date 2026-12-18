"""Isolate cache-layout drift using only the upstream decoder and eager MPS."""

import argparse
import json
import os
from pathlib import Path

from tokenizers import Tokenizer
import torch
import transformers

from metalport.benchmark import runtime_info
from .cache_decode import load, compare, Decoder, MODERN
from .graph_generate import PROMPTS


def run(name, root, steps):
    net = load(root / name, name, torch.float32, "eager")
    cfg = net.config
    layers = cfg.num_hidden_layers
    groups = (
        1
        if getattr(cfg, "multi_query", False)
        else getattr(cfg, "num_key_value_heads", cfg.num_attention_heads)
    )
    d = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    tokenizer = Tokenizer.from_file(str(root / name / "tokenizer.json"))
    sizes = (64, 128, 256)
    wrapped = [Decoder(net, capacity, True).eval() for capacity in sizes]
    result = []
    for i, prompt in enumerate(PROMPTS):
        tokens = torch.tensor(tokenizer.encode(prompt).ids, device="mps")[None]
        assert tokens.size(1) + steps < min(sizes)
        banks = [torch.zeros(layers, 2, 1, groups, n, d, device="mps") for n in sizes]
        past = None
        history = tokens
        for step in range(steps + 1):
            pos = history.size(1) - tokens.size(1)
            idx = torch.arange(pos, history.size(1), device="mps")
            ref = net(input_ids=history, use_cache=False, return_dict=True).logits[
                :, -1
            ]
            kw = dict(cache=past) if MODERN else dict(past_key_values=past)
            y = net(input_ids=tokens, use_cache=True, return_dict=True, **kw)
            past = y.cache if MODERN else y.past_key_values
            assert past.get_seq_length() == history.size(1)
            logits = [ref, y.logits[:, -1]]
            for decoder, cap, bank in zip(wrapped, sizes, banks, strict=True):
                mask = torch.zeros(1, 1, tokens.size(1), cap, device="mps")
                mask.masked_fill_(
                    torch.arange(cap, device="mps")[None, :] > idx[:, None], -torch.inf
                )
                logits.append(decoder(tokens, idx, mask, bank)[0][:, -1])
            choices = [int(x.argmax()) for x in logits]
            result.append(
                dict(
                    prompt=i,
                    step=step,
                    choices=choices,
                    errors=[
                        compare(logits[left], logits[right])
                        for left, right in [(1, 0), (3, 0), (3, 1), (2, 3), (4, 3)]
                    ],
                )
            )
            tokens = logits[3].argmax(-1)[:, None].contiguous()
            history = torch.cat((history, tokens), dim=1)
    return dict(name=name, runs=result)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("models", nargs="+")
    p.add_argument("--root", type=Path, default=Path(".cache/replay"))
    p.add_argument("--steps", type=int, default=12)
    a = p.parse_args()
    assert (
        __debug__
        and torch.backends.mps.is_available()
        and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "0"
    )
    torch.set_num_threads(1)
    data = dict(
        software=runtime_info(torch),
        transformers=transformers.__version__,
        steps=a.steps,
        choices=["uncached", "growing", "static64", "static128", "static256"],
        comparisons=[
            "growing vs uncached",
            "static128 vs uncached",
            "static128 vs growing",
            "static64 vs static128",
            "static256 vs static128",
        ],
        rows=[],
    )
    for model in a.models:
        row = run(model, a.root, a.steps)
        data["rows"].append(row)
        a.out.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
        print(
            "CHECK",
            model,
            sum(len(set(r["choices"])) == 1 for r in row["runs"]),
            [max(r["errors"][i] for r in row["runs"]) for i in range(5)],
            flush=True,
        )
        torch.mps.empty_cache()


if __name__ == "__main__":
    main()
