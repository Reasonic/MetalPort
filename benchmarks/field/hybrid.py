"""Replay mixed convolution and attention caches against a pretrained hybrid decoder."""

import argparse
import json
import os
from pathlib import Path

import torch
from torch.export import Dim
import transformers as tr

from metalport.benchmark import runtime_info
from metalport.graph import capture_dynamic
from metalport.runtime import Unsupported, session
from .cache_decode import load, compare
from .graph_generate import PROMPTS, LIMITS


class Hybrid(torch.nn.Module):
    def __init__(self, model, capacity, live):
        super().__init__()
        self.model = model
        self.capacity = capacity
        self.live = live

    def forward(self, ids, indices, mask, kv, conv):
        cfg = self.model.config
        cache = tr.StaticCache(config=cfg, max_cache_len=self.capacity)
        if self.live:
            kv = kv[..., : mask.shape[-1], :]
        a = c = 0
        for kind, layer in zip(cfg.layer_types, cache.layers, strict=True):
            layer.device, layer.dtype = kv.device, kv.dtype
            if kind == "conv":
                layer.conv_states[0] = conv[c]
                layer.has_previous_state[0] = layer.is_conv_states_initialized[0] = True
                layer.conv_kernel_size[0] = conv.shape[-1]
                layer.cumulative_length_linear = indices[:1].clone()
                c += 1
            else:
                layer.keys, layer.values = kv[a, 0], kv[a, 1]
                layer.is_initialized = True
                layer.cumulative_length = indices[:1].clone()
                a += 1
        return self.model(
            input_ids=ids,
            position_ids=indices[None],
            cache=cache,
            attention_mask={"full_attention": mask, "conv": None},
            use_cache=True,
            return_dict=True,
        ).logits


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--root", type=Path, default=Path(".cache/continuum/lfm"))
    parser.add_argument("--seed", type=int, default=45131)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--capacity", type=int, default=128)
    parser.add_argument(
        "--live", action="store_true", help="Attend only to the occupied cache prefix"
    )
    parser.add_argument("--journal", action="store_true")
    parser.add_argument("--prompts", action="store_true")
    parser.add_argument("--impl", choices=("eager", "sdpa"), default="eager")
    parser.add_argument(
        "--dtype", choices=("float32", "bfloat16", "float16"), default="float32"
    )
    args = parser.parse_args()
    cap = args.capacity
    assert __debug__ and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "0"
    assert 1 <= args.steps < cap - 8
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    dtype = getattr(torch, args.dtype)
    lock = json.loads(Path(__file__).with_name("hybrid-lock.json").read_bytes())
    model = load(args.root, "lfm", dtype, args.impl, lock)
    cfg = model.config
    heads = cfg.num_key_value_heads
    width = cfg.hidden_size // cfg.num_attention_heads
    attn = cfg.layer_types.count("full_attention")
    filters = cfg.layer_types.count("conv")
    assert filters and attn and filters + attn == len(cfg.layer_types)
    wrapped = Hybrid(model, cap, args.live).eval()

    def state(b):
        return (
            torch.zeros(attn, 2, b, heads, cap, width, device="mps", dtype=dtype),
            torch.zeros(
                filters, b, cfg.hidden_size, cfg.conv_L_cache, device="mps", dtype=dtype
            ),
        )

    def inputs(tokens, pos):
        b, n = tokens.shape
        idx = torch.arange(pos, pos + n, device="mps")
        used = cap
        if args.live:
            used = max(2, min(cap, pos + n)) if n == 1 else n
        mask = torch.zeros(b, 1, n, used, device="mps", dtype=dtype)
        mask.masked_fill_(
            torch.arange(used, device="mps")[None, :] > idx[:, None], -torch.inf
        )
        return tokens, idx, mask

    batch = Dim("batch", min=1, max=3)
    length = Dim("length", min=2, max=cap - 1)
    graphs = []
    for n in (5, 1):
        example = torch.full((2, n), 27, dtype=torch.long, device="mps")
        dims = (
            ({0: batch, 1: length}, {0: length}, {0: batch, 2: length})
            if n > 1
            else ({0: batch}, {}, {0: batch})
        )
        if args.live:
            dims[2][3] = length if n > 1 else Dim("context", min=2, max=cap)
        graph = capture_dynamic(
            wrapped,
            (*inputs(example, 0 if n > 1 else 4), *state(2)),
            (*dims, {2: batch}, {1: batch}),
            mutable_inputs=(3, 4),
            state_mode="journal" if args.journal else "staged",
            fuse_attention="auto",
        )
        graphs.append(graph)
        print("captured", n, graph.fusions, graph.native_sdpa_sites, flush=True)
        assert graph.native_sdpa_sites == (attn if args.impl == "sdpa" else 0)
        assert graph.fusions == attn - graph.native_sdpa_sites
    rows = []
    if args.prompts:
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(str(args.root / "tokenizer.json"))
        trials = [
            torch.tensor(tokenizer.encode(prompt).ids, device="mps")[None]
            for prompt in PROMPTS
        ]
    else:
        trials = [
            torch.randint(10, cfg.vocab_size, (b, k), device="mps")
            for b, k in [(1, 2), (2, 3), (3, 4), (2, cap - args.steps)]
        ]
    with session("mps") as stats:
        for ids in trials:
            b, n = ids.shape
            assert 1 < n <= cap - args.steps
            now, ref = state(b), state(b)
            oracle = None
            err = 0.0
            matches = 0
            for i in range(args.steps + 1):
                pos = n + i - 1 if i else 0
                params = inputs(ids, pos)
                graph = graphs[int(i > 0)]
                target = wrapped(*params, *ref)
                actual = graph.replay(*params, *now)
                assert torch.equal(actual, target) and torch.isfinite(actual).all()
                assert all(
                    torch.equal(x, y) and torch.isfinite(x).all()
                    for x, y in zip(now, ref)
                )
                plain = model(
                    input_ids=ids, cache=oracle, use_cache=True, return_dict=True
                )
                oracle = plain.cache
                err = max(err, compare(actual, plain.logits))
                chosen = actual[:, -1].argmax(-1)
                matches += int((chosen == plain.logits[:, -1].argmax(-1)).sum())
                ids = chosen[:, None].contiguous()
            assert not now[0][:, :, :, :, n + args.steps :].count_nonzero()
            for graph, k in zip(graphs, (2, 1)):
                before = tuple(x.clone() for x in now)
                for pos in (-1, cap):
                    try:
                        graph.replay(*inputs(ids.expand(b, k).contiguous(), pos), *now)
                    except Unsupported:
                        pass
                    else:
                        raise AssertionError("Accepted invalid position")
                    assert all(torch.equal(x, y) for x, y in zip(before, now))
            rows.append(
                dict(
                    batch=b,
                    prompt=n,
                    exact=args.steps + 1,
                    rejected=4,
                    matched=matches,
                    total=b * (args.steps + 1),
                    oracle_relative=err,
                )
            )
            print(rows[-1], flush=True)
        calls = stats["compiler/score_epilogue"]
        assert calls == sum(g.fusions * g.replays for g in graphs)
    data = dict(
        software=runtime_info(torch),
        transformers=tr.__version__,
        model="lfm",
        live=args.live,
        seed=args.seed,
        dtype=args.dtype,
        impl=args.impl,
        prompts=args.prompts,
        journal=args.journal,
        capacity=cap,
        steps=args.steps,
        rows=rows,
        calls=calls,
        limit=LIMITS[dtype],
    )
    args.out.write_text(json.dumps(data, indent=2) + "\n")
    assert all(
        r["matched"] == r["total"] and r["oracle_relative"] < LIMITS[dtype]
        for r in rows
    )


if __name__ == "__main__":
    main()
