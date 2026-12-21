"""Check dynamic cached decoding against complete pretrained causal LM forwards."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import traceback

import torch
from torch.export import Dim
import transformers as tr

from metalport.benchmark import runtime_info
from metalport.graph import capture_dynamic
from metalport.runtime import session, Unsupported

LOCK = json.loads(Path(__file__).with_name("transfer-lock.json").read_bytes())
FRESH = json.loads(Path(__file__).with_name("decode-lock.json").read_bytes())
LOCK.update(FRESH)
MODERN = int(tr.__version__.split(".")[0]) >= 5


class Decoder(torch.nn.Module):
    def __init__(self, model, capacity, weights, live=False):
        super().__init__()
        self.model = model
        self.capacity = capacity
        self.weights = weights
        self.live = live

    def forward(self, ids, indices, mask, kv):
        # Some model implementations derive the mask from the cache's declared
        # width, even when the caller provides an explicit attention mask.
        width = mask.shape[-1] if self.live else self.capacity
        cache = tr.StaticCache(config=self.model.config, max_cache_len=width)
        if self.live:
            # Keep the allocation stable, but avoid padding the matmul with
            # unused keys. The mask width is an exportable symbolic length.
            kv = kv[..., : mask.shape[-1], :]
        for i, layer in enumerate(cache.layers):
            layer.keys = kv[i, 0]
            layer.values = kv[i, 1]
            layer.device = kv.device
            layer.dtype = kv.dtype
            layer.is_initialized = True
            if MODERN:
                layer.cumulative_length = indices[:1].clone()
        args = (
            dict(cache=cache)
            if MODERN
            else dict(past_key_values=cache, cache_position=indices)
        )
        if self.model.config.model_type == "bloom":
            # BLOOM accepts a 2D ALiBi mask and derives causal positions from the cache.
            mask = torch.isfinite(mask[:, 0, -1, :]).long()
        else:
            args["position_ids"] = indices[None]
        result = self.model(
            input_ids=ids,
            attention_mask=mask,
            use_cache=True,
            output_attentions=self.weights,
            return_dict=True,
            **args,
        )
        if self.weights:
            return (result.logits, *result.attentions)
        return (result.logits,)


def load(path, model, dtype, impl, lock=LOCK):
    for name, field in (
        ("config.json", "config"),
        ("tokenizer.json", "tokenizer"),
        ("model.safetensors", "weights"),
    ):
        key = field + "_sha256"
        if key in lock[model]:
            with (path / name).open("rb") as f:
                assert hashlib.file_digest(f, "sha256").hexdigest() == lock[model][key]
    attention = {} if impl == "auto" else {"attn_implementation": impl}
    return (
        tr.AutoModelForCausalLM.from_pretrained(
            path,
            dtype=dtype,
            **attention,
            use_safetensors=True,
            local_files_only=True,
            trust_remote_code=False,
        )
        .eval()
        .to("mps")
    )


def compare(x, y):
    x, y = x.float(), y.float()
    err = float((x - y).norm() / y.norm().clamp_min(1e-8))
    assert 0 <= err < float("inf"), err
    return err


def compare_cache(x, y):
    """Skip full reductions on exact finite buffers, retaining mismatch errors."""
    if torch.equal(x, y):
        # Equality alone also accepts matching infinities.
        assert torch.isfinite(x).all(), "Nonfinite cache"
        return 0.0, True
    return compare(x, y), False


def key_width(capacity, start, count, bucket):
    """Keep prompt shapes exact and round only incremental cache reads."""
    if bucket < 1 or count < 1 or capacity < 2:
        raise ValueError("Expected positive length, bucket and capacity >= 2")
    width = start + count
    if start > 0:
        width = ((width + bucket - 1) // bucket) * bucket
    # Invalid positions are still checked by the replay graph.
    return max(2, min(capacity, width))


def causal_mask(indices, batch, width, dtype):
    """Hide both future tokens and any padding in a bucketed cache."""
    future = torch.arange(width, device=indices.device)[None, :] > indices[:, None]
    return torch.zeros(
        batch, 1, indices.numel(), width, dtype=dtype, device=indices.device
    ).masked_fill_(future, -torch.inf)


def evaluate(net, args, row):
    cfg = net.config
    impl = cfg._attn_implementation
    if impl not in ("sdpa", "eager") or args.impl not in ("auto", impl):
        raise ValueError(
            f"Unexpected attention implementation {impl!r} for {args.impl!r}"
        )
    row["impl"] = impl
    dtype = net.dtype
    layers = cfg.num_hidden_layers
    groups = getattr(cfg, "num_key_value_heads", cfg.num_attention_heads)
    if getattr(cfg, "multi_query", False):
        groups = 1
    width = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    cap = args.capacity
    wrapped = Decoder(net, cap, args.weights, args.live).eval()

    def cache(b):
        # A spare slot keeps the active view strided even at full capacity.
        # Older torch.export versions otherwise specialize on length != cap.
        return torch.zeros(
            layers, 2, b, groups, cap + int(args.live), width, dtype=dtype, device="mps"
        )

    def inputs(tokens, start, kv):
        b, n = tokens.shape
        idx = torch.arange(start, start + n, device="mps")
        width = key_width(cap, start, n, args.key_bucket) if args.live else cap
        mask = causal_mask(idx, b, width, dtype)
        return tokens, idx, mask, kv

    b = Dim("batch", min=1, max=3)
    m = Dim("sequence", min=1, max=cap - 1)
    axes = {0: b, 2: m}
    if args.live:
        axes[3] = m
    dims = ({0: b, 1: m}, {0: m}, axes, {2: b})
    ex = inputs(torch.full((2, 5), 27, dtype=torch.long, device="mps"), 0, cache(2))
    start = time.monotonic()
    options = dict(
        mutable_inputs=(3,),
        **({"state_mode": "journal"} if args.journal else {}),
        fuse_attention="auto"
        if args.auto
        else "scores"
        if args.scores
        else not args.ordered,
    )
    graph = capture_dynamic(wrapped, ex, dims, **options)
    graphs = [graph]
    if args.live:
        # One prefill graph and one single-token graph. The latter has an
        # independent dynamic key length and a fixed query length of one.
        step = inputs(ex[0][:, :1].contiguous(), 4, cache(2))
        dims = ({0: b}, {}, {0: b, 3: Dim("context", min=2, max=cap)}, {2: b})
        decode = capture_dynamic(wrapped, step, dims, **options)
        assert (graph.fusions, graph.native_sdpa_sites) == (
            decode.fusions,
            decode.native_sdpa_sites,
        )
        graphs.append(decode)
    row.update(sites=graph.fusions, export_s=time.monotonic() - start)
    if args.auto:
        row["native_sdpa_sites"] = graph.native_sdpa_sites
        expected = layers if impl == "sdpa" else 0
        assert graph.native_sdpa_sites == expected
        assert graph.fusions == layers - expected
    else:
        assert graph.fusions == (0 if args.ordered else layers)
    row["runs"] = []
    widths = set()
    sampled = torch.mps.driver_allocated_memory()
    torch.manual_seed(args.seed)
    if args.prompts:
        from .graph_generate import PROMPTS
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(str(args.root / row["name"] / "tokenizer.json"))
    with session("mps") as stats:
        for i in range(args.trials):
            b = (1, 2, 3)[i % 3]
            prompt = (7 + 11 * i) % (cap - args.steps - 2) + 2
            if args.prompts:
                b = 1
                data = tokenizer.encode(PROMPTS[i]).ids
                prompt = len(data)
                assert 0 < prompt < cap - args.steps
                tokens = torch.tensor(data, dtype=torch.long, device="mps")[None]
            else:
                tokens = torch.randint(10, cfg.vocab_size, (b, prompt), device="mps")
            eager, current = cache(b), cache(b)
            eager_ms, replay_ms = [], []
            errors = [0.0, 0.0, 0.0]
            matched, total = 0, 0
            exact = 0
            oracle_matched = 0
            oracle_error = 0.0
            eager_oracle_matched = 0
            eager_oracle_error = 0.0
            replay_tokens = history = tokens
            for j in range(args.steps + 1):
                graph = graphs[0 if j == 0 else -1]
                pos = 0 if j == 0 else prompt + j - 1
                ts, idx, mask, _ = inputs(tokens, pos, current)
                if j:
                    widths.add(mask.shape[-1])
                torch.mps.synchronize()
                for mode in (1, 0) if (i + j) % 2 else (0, 1):
                    begin = time.perf_counter()
                    if mode == 0:
                        reference = wrapped(ts, idx, mask, eager)
                        torch.mps.synchronize()
                        eager_ms.append(1000 * (time.perf_counter() - begin))
                    else:
                        replay = graph.replay(
                            replay_tokens
                            if getattr(args, "independent", False)
                            else ts,
                            idx,
                            mask,
                            current,
                        )
                        replay_ms.append(1000 * (time.perf_counter() - begin))
                assert torch.isfinite(reference[0]).all(), "Nonfinite eager logits"
                assert torch.isfinite(replay[0]).all(), "Nonfinite replay logits"
                if j % 32 == 0 or j == args.steps:
                    sampled = max(sampled, torch.mps.driver_allocated_memory())
                pred = replay[0][:, -1, :].argmax(-1)
                want = reference[0][:, -1, :].argmax(-1)
                tokens = want[:, None].contiguous()
                replay_tokens = pred[:, None].contiguous()
                if args.oracle:
                    # Cross-check the cache harness against the unwrapped LM.
                    plain = net(
                        input_ids=history, use_cache=False, return_dict=True
                    ).logits[:, -1]
                    uncached_choice = plain.argmax(-1)
                    oracle_matched += int((pred == uncached_choice).sum())
                    eager_oracle_matched += int((want == uncached_choice).sum())
                    oracle_error = max(oracle_error, compare(replay[0][:, -1], plain))
                    eager_oracle_error = max(
                        eager_oracle_error, compare(reference[0][:, -1], plain)
                    )
                    history = torch.cat((history, tokens), dim=1)
                matched += int((pred == want).sum())
                total += b
                # Both logit tensors have already passed the finite checks.
                same_logits = torch.equal(replay[0], reference[0])
                if not same_logits:
                    errors[0] = max(errors[0], compare(replay[0], reference[0]))
                cache_error, same_cache = compare_cache(current, eager)
                errors[1] = max(errors[1], cache_error)
                same = same_logits and same_cache
                if args.weights:
                    got_maps, want_maps = (
                        torch.stack(replay[1:]),
                        torch.stack(reference[1:]),
                    )
                    errors[2] = max(errors[2], compare(got_maps, want_maps))
                    same = same and torch.equal(got_maps, want_maps)
                exact += int(same)
            assert not current[:, :, :, :, prompt + args.steps :].count_nonzero()
            row["runs"].append(
                dict(
                    bytes_per_cache=eager.nbytes,
                    batch=b,
                    prompt=prompt,
                    errors=errors,
                    matched=matched,
                    total=total,
                    exact=exact,
                    oracle_matched=oracle_matched if args.oracle else None,
                    oracle_error=oracle_error if args.oracle else None,
                    eager_oracle_matched=eager_oracle_matched if args.oracle else None,
                    eager_oracle_error=eager_oracle_error if args.oracle else None,
                    eager_ms=eager_ms,
                    replay_ms=replay_ms,
                )
            )
            print("TRIAL", row["name"], i, matched, total, errors, flush=True)
        row.update(
            bounded_products=stats["compiler/fused_baddbmm"],
            direct_metal=stats["compiler/direct_metal_sdpa"],
            partial_commits=stats["graph/partial_commit"],
            slice_updates=stats["graph/slice_update"],
            journal_snapshots=stats["graph/journal_snapshot"],
            journal_spans=stats["graph/journal_span"],
            index_checks_valid=stats["graph/dynamic_index_check"],
        )
        before = current.clone()
        for bad, pos in (
            (torch.full_like(tokens, cfg.vocab_size), 0),
            (tokens, cap),
            (tokens, -1),
        ):
            try:
                graph.replay(*inputs(bad, pos, current))
            except Unsupported:
                pass
            else:
                raise AssertionError("Accepted out-of-range input")
            assert torch.equal(before, current)
        row["rejected"] = 3
        if args.scores or args.auto:
            assert stats["compiler/score_epilogue"] == sum(
                g.replays * g.fusions for g in graphs
            )
        assert stats["compiler/fused_region"] == sum(
            g.replays * g.fusions for g in graphs
        )
        row.update(
            decode_widths=sorted(widths),
            sampled_driver_bytes=sampled,
            replays=sum(g.replays for g in graphs),
            calls=stats["compiler/fused_region"],
            index_checks=stats["graph/dynamic_index_check"],
            checked_sites=sum(g.checked_indices for g in graphs),
        )
    from .graph_generate import LIMITS

    row["limit"] = LIMITS[dtype]
    if args.oracle:
        assert all(
            r["oracle_matched"] == r["total"] and r["oracle_error"] < row["limit"]
            for r in row["runs"]
        ), "Uncached comparison failed"
    if args.scores or args.ordered or args.auto:
        assert all(r["exact"] == args.steps + 1 for r in row["runs"]), (
            "Lost exact equality"
        )
    assert all(
        r["matched"] == r["total"] and max(r["errors"]) < row["limit"]
        for r in row["runs"]
    ), "Numerical or token mismatch"


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("models", nargs="+")
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--root", type=Path, default=Path(".cache/replay"))
    p.add_argument("--trials", type=int, default=3)
    p.add_argument("--capacity", type=int, default=64)
    p.add_argument("--seed", type=int, default=41564)
    p.add_argument("--steps", type=int, default=4)
    p.add_argument("--weights", action="store_true")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--ordered", action="store_true")
    group.add_argument("--scores", action="store_true")
    group.add_argument(
        "--auto",
        action="store_true",
        help="Keep native SDPA and fuse eligible score operations",
    )
    p.add_argument(
        "--live",
        action="store_true",
        help="Slice the cache to the active prefix with separate prefill and decode graphs",
    )
    p.add_argument(
        "--independent", action="store_true", help="Feed each decoder its own choices"
    )
    p.add_argument("--journal", action="store_true")
    p.add_argument(
        "--key-bucket",
        type=int,
        default=1,
        help="With --live, round decode widths up to this many keys and mask padding",
    )
    p.add_argument("--prompts", action="store_true")
    p.add_argument(
        "--oracle",
        action="store_true",
        help="also compare with uncached prefix evaluation",
    )
    p.add_argument(
        "--impl",
        default="eager",
        choices=["eager", "sdpa", "auto"],
        help="Use auto to keep each checkpoint's Transformers attention selection",
    )
    p.add_argument(
        "--dtype", default="float32", choices=["float32", "float16", "bfloat16"]
    )
    a = p.parse_args()
    assert (
        __debug__
        and torch.backends.mps.is_available()
        and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "0"
    )
    assert 1 <= a.steps < a.capacity - 3 and a.capacity >= 8 and a.trials >= 1
    torch.set_num_threads(1)
    if a.prompts:
        from .graph_generate import PROMPTS

        a.trials = len(PROMPTS)
    if a.impl == "sdpa" and (a.scores or a.weights):
        p.error("Returning weights or compiling scores requires eager attention")
    if not 1 <= a.key_bucket <= a.capacity or (a.key_bucket != 1 and not a.live):
        p.error("--key-bucket requires --live and a width within the cache capacity")
    impl = "eager" if a.scores or a.weights else a.impl
    data = dict(
        software=runtime_info(torch),
        ordered=a.ordered,
        scores=a.scores,
        auto=a.auto,
        oracle=a.oracle,
        independent=a.independent,
        journal=a.journal,
        live=a.live,
        key_bucket=a.key_bucket,
        prompts=a.prompts,
        transformers=tr.__version__,
        implicit_fallback=False,
        seed=a.seed,
        capacity=a.capacity,
        steps=a.steps,
        dtype=a.dtype,
        weights=a.weights,
        impl=a.impl,
        rows=[],
    )
    if a.fetch:
        from huggingface_hub import snapshot_download

        for model in a.models:
            spec = LOCK[model]
            snapshot_download(
                spec["model"],
                revision=spec["revision"],
                local_dir=a.root / model,
                allow_patterns=["config.json", "model.safetensors", "tokenizer.json"],
            )
    for model in a.models:
        row = dict(name=model, passed=False)
        try:
            evaluate(load(a.root / model, model, getattr(torch, a.dtype), impl), a, row)
            row["passed"] = True
        except Exception as exc:
            traceback.print_exc()
            row.update(error=type(exc).__name__, detail=str(exc)[:250])
        print("CHECK", model, row["passed"], row.get("detail", "")[:123], flush=True)
        data["rows"].append(row)
        a.out.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
        torch.mps.empty_cache()
    if not all(r["passed"] for r in data["rows"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
