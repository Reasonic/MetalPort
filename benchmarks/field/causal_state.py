"""Inspect every live key and value against a fresh Transformers cache per prefix."""

import argparse
import json
import os
from pathlib import Path

from tokenizers import Tokenizer
import torch
import transformers

from metalport.benchmark import runtime_info
from metalport.graph import capture_decoder
from .cache_decode import LOCK, MODERN, load
from .causal_replay import digest
from .verify_prefix import LAYERS

# Teacher forcing visits prefixes that greedy decoding might never generate.
TEXT = """An engineer is reading a book on the 8:42 train. A message arrives.
'Please send the tide tables for Thursday.' Who might have sent it?

On the previous evening, her team had tested three sensors near a harbor.
One sensor recorded water levels. Another counted waves. A third took a
photograph whenever the waves were higher than two meters. The clocks were
synchronized at sunrise. By noon the third clock was sixteen seconds fast.
She opened the latest log and began a small calculation.

def offset(hour, minutes):
    seconds = (hour - 6) * 3600 + minutes * 60
    return round(seconds * 16 / (6 * 3600), 3)

The team keeps messages in several languages. The next message was in Thai.
วันนี้อากาศดี แต่คลื่นสูงขึ้นเรื่อย ๆ
A map showed the road to the lighthouse and a dotted line leading offshore.
The engineer noticed an error in the date on the first photograph. She
checked the timestamps again and wrote a reply before the next station.
"""
CAPACITY = 161


@torch.inference_mode()
def run(root, name):
    model = load(root / name, name, torch.float32, "auto")
    tokens = Tokenizer.from_file(str(root / name / "tokenizer.json")).encode(TEXT)
    raw = tokens.ids[:CAPACITY]
    assert len(raw) == CAPACITY
    ids = torch.tensor([raw], device="mps", dtype=torch.long)
    plan = capture_decoder(model, CAPACITY)
    different_logits = []
    different_cache = []
    different_choices = []
    elements = 0
    for n in range(1, CAPACITY + 1):
        token = ids[:, n - 1 : n]
        current = plan.prefill(token) if n == 1 else plan.step(token)
        assert plan.length == n
        ref = model(input_ids=ids[:, :n], use_cache=True, return_dict=True)
        cache = ref.cache if MODERN else ref.past_key_values
        assert len(cache.layers) == LAYERS[name]
        keys_values = torch.stack(
            [torch.stack([layer.keys, layer.values]) for layer in cache.layers]
        )
        # Compare the whole active buffer on the CPU, including all older rows.
        gold = ref.logits[:, -1].cpu()
        live = plan._bank[..., :n, :].contiguous().cpu()
        expected = keys_values.cpu()
        current = current.cpu()
        assert all(
            t.dtype == torch.float32 and t.isfinite().all()
            for t in (current, gold, live, expected)
        )
        assert live.shape == expected.shape and gold.shape == current.shape
        elements += live.numel()
        if not torch.equal(live, expected):
            different_cache.append(n)
        if not torch.equal(current, gold):
            different_logits.append(n)
        if not torch.equal(current.argmax(-1), gold.argmax(-1)):
            different_choices.append(n)
        del ref, cache, keys_values
    return dict(
        model=name,
        weights_sha256=LOCK[name]["weights_sha256"],
        input_sha256=digest(raw),
        attention=model.config._attn_implementation,
        layers=LAYERS[name],
        capacity=CAPACITY,
        elements=elements,
        incremental=plan.incremental,
        refreshes=plan.refreshes,
        different_logits=different_logits,
        different_cache=different_cache,
        different_choices=different_choices,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("model", choices=sorted(LAYERS))
    args = parser.parse_args()
    if (
        not __debug__
        or args.output.exists()
        or not torch.backends.mps.is_available()
        or os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "0") != "0"
    ):
        parser.error("Requires MPS, assertions, no fallback and a new output")
    torch.set_num_threads(1)
    data = dict(
        software=runtime_info(torch),
        transformers=transformers.__version__,
        implicit_fallback=False,
        run=run(args.root, args.model),
    )
    with args.output.open("x") as out:
        json.dump(data, out, indent=2, allow_nan=False)
        out.write("\n")
    row = data["run"]
    print(row)
    if any(
        row[key] for key in ("different_logits", "different_cache", "different_choices")
    ):
        raise SystemExit("Detected a difference from a fresh cache")


if __name__ == "__main__":
    main()
