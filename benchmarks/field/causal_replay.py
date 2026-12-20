"""Compare aligned decoder steps with the unmodified model and an eager KV cache."""

import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import statistics
import time

from tokenizers import Tokenizer
import torch
import transformers

from metalport.benchmark import runtime_info
from metalport.graph import capture_decoder
from .cache_decode import Decoder, LOCK, causal_mask, compare, load
from .graph_generate import LIMITS, PROMPTS

# Separate from the prompts used to investigate projection shape sensitivity.
HELD_OUT = (
    "Compose a polite note asking a neighbor to return a borrowed garden tool.",
    "What are three differences between HTTP/2 and HTTP/3?",
    "แปลเป็นภาษาอังกฤษ วันนี้อากาศดี เราจะไปเดินเล่นกัน",
    "Complete the function.\n\ndef unique(xs):\n    # Preserve insertion order.\n",
)
LIMIT = LIMITS[torch.float32]


def digest(data):
    return hashlib.sha256(json.dumps(data).encode()).hexdigest()


def quality(errors, choices, reference):
    return dict(
        exact=errors.count(0.0),
        choices=sum(a == b for a, b in zip(choices, reference, strict=True)),
        max_relative_l2=max(errors),
        worst_step=errors.index(max(errors)),
        passed=max(errors) < LIMIT and choices == reference,
        token_sha256=digest(choices),
    )


def clocked(fn):
    torch.mps.synchronize()
    begin = time.perf_counter()
    out = fn()
    torch.mps.synchronize()
    return out, (time.perf_counter() - begin) * 1000


def timing(times):
    return {
        k: dict(count=len(v), total_ms=sum(v), median_ms=statistics.median(v))
        for k, v in times.items()
        if v
    }


@torch.inference_mode()
def evaluate(args, name):
    net = load(args.root / name, name, torch.float32, args.impl)
    tokenizer = Tokenizer.from_file(str(args.root / name / "tokenizer.json"))
    cfg = net.config
    attention = cfg._attn_implementation
    start = time.perf_counter()
    plan = capture_decoder(net, args.capacity)
    build_s = time.perf_counter() - start
    baseline = Decoder(net, args.capacity, False, live=True).eval()
    rows = []
    prompts = HELD_OUT if args.held_out else PROMPTS
    for i, prompt in enumerate(prompts[: args.prompts]):
        raw = tokenizer.encode(prompt).ids
        assert 0 < len(raw) <= args.capacity - args.steps
        history = token = torch.tensor(raw, device="mps", dtype=torch.long)[None]
        if args.baseline:
            dim = (
                getattr(cfg, "head_dim", None)
                or cfg.hidden_size // cfg.num_attention_heads
            )
            groups = (
                getattr(cfg, "num_key_value_heads", None) or cfg.num_attention_heads
            )
            bank = torch.zeros(
                cfg.num_hidden_layers,
                2,
                1,
                groups,
                args.capacity + 1,
                dim,
                device="mps",
                dtype=torch.float32,
            )
        errors = []
        prior = []
        reference = []
        choices = []
        before = []
        costs = {k: [] for k in ("full", "aligned", "cached", "incremental", "refresh")}
        refresh = []
        for j in range(args.steps + 1):

            def uncached():
                return net(input_ids=history, use_cache=False, return_dict=True).logits[
                    :, -1
                ]

            def aligned():
                return plan.step(token) if j else plan.prefill(token)

            def ordinary():
                n = history.size(1)
                ids = torch.arange(n - token.size(1), n, device="mps")
                mask = causal_mask(ids, 1, n, torch.float32)
                return baseline(token, ids, mask, bank)[0][:, -1]

            calls = [("full", uncached), ("aligned", aligned)]
            if args.baseline:
                calls.append(("cached", ordinary))
            # Rotate execution order to avoid always timing one path first.
            shift = (i + j) % len(calls)
            values = {}
            refreshed = plan.refreshes
            for label, call in calls[shift:] + calls[:shift]:
                values[label], ms = clocked(call)
                if j:
                    costs[label].append(ms)
                    if label == "aligned":
                        if plan.refreshes > refreshed:
                            refresh.append(history.size(1))
                            costs["refresh"].append(ms)
                        else:
                            costs["incremental"].append(ms)
            assert plan.length == history.size(1)
            assert all(
                v.shape == values["full"].shape
                and v.dtype == torch.float32
                and bool(torch.isfinite(v).all())
                for v in values.values()
            )
            gold = values["full"]
            current = values["aligned"]
            errors.append(compare(current, gold))
            reference.append(int(gold.argmax(-1).item()))
            # The aligned plan drives generation. A mismatch cannot be
            # hidden by feeding it the unmodified model's chosen token.
            token = current.argmax(-1, keepdim=True)
            choices.append(int(token.item()))
            if args.baseline:
                prior.append(compare(values["cached"], gold))
                before.append(int(values["cached"].argmax(-1).item()))
            history = torch.cat((history, token), dim=1)
        row = dict(
            prompt=i,
            length=len(raw),
            input_sha256=digest(raw),
            positions=args.steps + 1,
            reference_sha256=digest(reference),
            aligned=quality(errors, choices, reference),
            refresh=refresh,
            times=timing(costs),
        )
        if args.baseline:
            row["cached"] = quality(prior, before, reference)
        rows.append(row)
        print(name, args.impl, i, row["aligned"], "refresh", len(refresh), flush=True)
    assert plan.incremental + plan.refreshes == args.steps * len(rows)
    return dict(
        model=name,
        checkpoint=LOCK[name]["model"],
        revision=LOCK[name]["revision"],
        weights_sha256=LOCK[name]["weights_sha256"],
        attention=attention,
        alignment=asdict(plan.alignment),
        capture_s=build_s,
        rows=rows,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("models", nargs="+", choices=sorted(LOCK))
    parser.add_argument("--capacity", type=int, default=128)
    parser.add_argument("--steps", type=int, default=96)
    parser.add_argument("--impl", choices=("auto", "eager"), default="auto")
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--held-out", action="store_true")
    parser.add_argument("--prompts", type=int)
    args = parser.parse_args()
    count = len(HELD_OUT if args.held_out else PROMPTS)
    if args.prompts is None:
        args.prompts = count
    if (
        not __debug__
        or not torch.backends.mps.is_available()
        or os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "0") != "0"
        or not 1 <= args.prompts <= count
        or not 1 <= args.steps < args.capacity
        or args.output.exists()
        or len(set(args.models)) != len(args.models)
    ):
        parser.error(
            "Requires MPS, assertions, no fallback, valid lengths, unique models and a new output"
        )
    torch.set_num_threads(1)
    data = dict(
        software=runtime_info(torch),
        transformers=transformers.__version__,
        implicit_fallback=False,
        limit=LIMIT,
        capacity=args.capacity,
        steps=args.steps,
        impl=args.impl,
        held_out=args.held_out,
        baseline=args.baseline,
        runs=[],
    )
    for name in args.models:
        data["runs"].append(evaluate(args, name))
        torch.mps.empty_cache()
    with args.output.open("x") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")
    if any(not row["aligned"]["passed"] for run in data["runs"] for row in run["rows"]):
        raise SystemExit("At least one aligned sequence missed the quality limit")


if __name__ == "__main__":
    main()
