"""Compare attention implementations at identical layers and input positions."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch
from torch.export import Dim

from .cache_decode import load, Decoder, compare
from metalport.benchmark import runtime_info
from metalport.compiler import selected_attention as selected
from metalport.graph import capture_dynamic


@torch.inference_mode()
def test(name, path, steps, seed):
    model = load(path / name, name, torch.float32, "eager")
    cfg = model.config
    depth = cfg.num_hidden_layers
    heads = cfg.num_attention_heads
    kv_heads = getattr(cfg, "num_key_value_heads", heads)
    dim = cfg.hidden_size // heads
    cap = 64
    wrapped = Decoder(model, cap, True).eval()

    def kv(b):
        return torch.zeros(depth, 2, b, kv_heads, cap, dim, device="mps")

    def inputs(tokens, start):
        ids = torch.arange(start, start + tokens.size(-1), device="mps")
        mask = torch.zeros(tokens.size(0), 1, tokens.size(-1), cap, device="mps")
        mask.masked_fill_(
            torch.arange(cap, device="mps")[None, :] > ids[:, None], -torch.inf
        )
        return tokens, ids, mask

    b = Dim("batch", min=1, max=3)
    m = Dim("sequence", min=1, max=63)
    ex = (*inputs(torch.ones(2, 5, device="mps", dtype=torch.long), 0), kv(2))
    g = capture_dynamic(
        wrapped,
        ex,
        ({0: b, 1: m}, {0: m}, {0: b, 2: m}, {2: b}),
        mutable_inputs=(3,),
        fuse_attention=True,
    )
    torch.manual_seed(seed)
    tokens = torch.randint(10, cfg.vocab_size, (1, 9), device="mps")
    cache = kv(1)
    refs = []
    for j in range(steps + 1):
        data = inputs(tokens, 0 if j == 0 else 8 + j)
        y = wrapped(*data, cache)
        refs.append((data, y, cache.clone()))
        tokens = y[0][:, -1].argmax(-1)[:, None].contiguous()

    kernel = selected._reduce
    results = []
    for route in (
        "fused",
        "native",
        "weights_only",
        "product_only",
        "first",
        "prefill",
        "last",
    ):
        actual = kv(1)
        rows = []
        counter = 0

        def run(scores, values, axis, visible, ids=None):
            nonlocal counter
            assert visible and ids is None and axis == 0
            layer = counter % depth
            counter += 1
            if (
                route == "native"
                or (route == "first" and layer == 0)
                or (route == "last" and layer == depth - 1)
                or (route == "prefill" and scores.size(-2) > 1)
            ):
                p = scores.softmax(-1)
                return p @ values, p
            value, p = kernel(scores, values, axis, visible)
            if route == "product_only":
                return value, scores.softmax(-1)
            if route == "weights_only":
                return p @ values, p
            return value, p

        with patch.object(selected, "_reduce", run):
            for args, want, state in refs:
                out = g.replay(*args, actual)
                assert len(out) == depth + 1
                per_layer = []
                for x, y in zip(out[1:], want[1:], strict=True):
                    per_layer.append(
                        dict(
                            relative=compare(x, y), absolute=float((x - y).abs().max())
                        )
                    )
                rows.append(
                    dict(
                        logits=compare(out[0], want[0]),
                        cache=compare(actual, state),
                        attention=compare(torch.stack(out[1:]), torch.stack(want[1:])),
                        layers=per_layer,
                    )
                )
        assert counter == depth * (steps + 1)
        results.append(dict(route=route, steps=rows))
        worst = max(rows, key=lambda r: r["attention"])
        print(
            name,
            route,
            round(worst["attention"], 10),
            max(range(depth), key=lambda i: worst["layers"][i]["relative"]),
            max(r["logits"] for r in rows),
            flush=True,
        )
    return dict(name=name, results=results)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("models", nargs="+")
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--seed", type=int, default=41564)
    p.add_argument("--root", type=Path, default=Path(".cache/replay"))
    args = p.parse_args()
    assert __debug__
    data = dict(software=runtime_info(torch), rows=[])
    for name in args.models:
        data["rows"].append(test(name, args.root, args.steps, args.seed))
        args.output.write_text(json.dumps(data, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
