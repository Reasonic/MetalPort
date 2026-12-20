"""Replay the four FP32 cache discrepancies from the continuity sweep row by row."""

import argparse
import json
import os
from pathlib import Path

import torch
import transformers

from metalport.benchmark import runtime_info
from metalport.graph import capture_decoder
from .cache_decode import Decoder, LOCK, causal_mask, compare, load
from .causal_replay import digest, quality

CONTROLS = (
    Path(__file__).resolve().parents[2]
    / "evidence/field/continuity/decode-controls.json"
)


def control(seed):
    (row,) = [r for r in json.loads(CONTROLS.read_bytes())["rows"] if r["seed"] == seed]
    assert row["torch"] == str(torch.__version__).split("+")[0]
    assert not row["passed"] and row["dtype"] == "float32" and row["oracle"]
    assert row["weights"] and not row["prompts"] and row["impl"] == "eager"
    return row


@torch.inference_mode()
def run(root, seed, preserve, expand_attention):
    prior = control(seed)
    name, capacity, steps = prior["name"], prior["capacity"], prior["steps"]
    net = load(root / name, name, torch.float32, prior["impl"])
    rows = max(
        (i % 3 + 1) * ((7 + 11 * i) % (capacity - steps - 2) + 2 + steps)
        for i in range(prior["trials"])
    )
    plan = capture_decoder(net, max(capacity, rows) if preserve else capacity)
    baseline = Decoder(net, capacity, True).eval()
    cfg = net.config
    groups = getattr(cfg, "num_key_value_heads", cfg.num_attention_heads)
    dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    torch.manual_seed(seed)
    trials = []
    for trial in range(prior["trials"]):
        b = trial % 3 + 1
        n = (7 + 11 * trial) % (capacity - steps - 2) + 2
        ids = torch.randint(10, cfg.vocab_size, (b, n), device="mps")
        tokens = ids
        bank = torch.zeros(
            cfg.num_hidden_layers,
            2,
            b,
            groups,
            capacity,
            dim,
            device="mps",
            dtype=torch.float32,
        )
        old = []
        gold = []
        errors = []
        # The original cache drove the historical traces. Keep its choices
        # and confirm the measured discrepancy before testing an alternative.
        for step in range(steps + 1):
            pos = torch.arange(ids.size(1) - tokens.size(1), ids.size(1), device="mps")
            mask = causal_mask(pos, b, capacity, torch.float32)
            cached = baseline(tokens, pos, mask, bank)[0][:, -1]
            ref = net(input_ids=ids, use_cache=False, return_dict=True).logits[:, -1]
            assert torch.isfinite(cached).all() and torch.isfinite(ref).all()
            gold.append(ref.clone())
            tokens = cached.argmax(-1, keepdim=True)
            old.extend(tokens.flatten().tolist())
            errors.append(compare(cached, ref))
            ids = torch.cat([ids, tokens], dim=1)
        del bank
        full = torch.stack(gold)
        observed = torch.empty_like(full)
        separate = torch.empty_like(full)
        from contextlib import nullcontext
        from .batch_alignment import preserve_batch

        with (
            preserve_batch(plan, b, n + steps, expand_attention)
            if preserve
            else nullcontext()
        ):
            for i in range(b):
                for j in range(steps + 1):
                    prefix = ids[i : i + 1, : n + j].contiguous()
                    result = plan.step(prefix[:, -1:]) if j else plan.prefill(prefix)
                    single = net(
                        input_ids=prefix, use_cache=False, return_dict=True
                    ).logits[:, -1]
                    observed[j, i] = result[0]
                    separate[j, i] = single[0]
        assert torch.isfinite(observed).all() and torch.isfinite(separate).all()

        def choices(values):
            return values.argmax(-1).flatten().tolist()

        def score(values, reference):
            return quality(
                [compare(x, y) for x, y in zip(values, reference, strict=True)],
                choices(values),
                choices(reference),
            )

        row = dict(
            trial=trial,
            batch=b,
            prompt=n,
            input_sha256=digest(ids[:, :n].tolist()),
            ordinary=quality(errors, old, choices(full)),
            aligned_batch=score(observed, full),
            single_batch=score(separate, full),
            aligned_single=score(observed, separate),
            equal_vectors=int((observed.cpu() == separate.cpu()).all(-1).sum()),
        )
        trials.append(row)
        print(
            trial,
            b,
            n,
            *(
                row[k]["max_relative_l2"]
                for k in ("ordinary", "aligned_batch", "single_batch", "aligned_single")
            ),
            flush=True,
        )
    return dict(
        seed=seed,
        model=name,
        weights_sha256=LOCK[name]["weights_sha256"],
        capacity=capacity,
        steps=steps,
        incremental=plan.incremental,
        refreshes=plan.refreshes,
        replicated=max(r["ordinary"]["max_relative_l2"] for r in trials)
        == prior["oracle_error"],
        trials=trials,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("seed", type=int)
    parser.add_argument("--preserve-batch", action="store_true")
    parser.add_argument("--expand-attention", action="store_true")
    args = parser.parse_args()
    if args.expand_attention and not args.preserve_batch:
        parser.error("--expand-attention requires --preserve-batch")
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
        run=run(args.root, args.seed, args.preserve_batch, args.expand_attention),
        **(dict(preserve_batch=True) if args.preserve_batch else {}),
    )
    with args.output.open("x") as out:
        json.dump(data, out, indent=2, allow_nan=False)
        out.write("\n")
    if not data["run"]["replicated"]:
        raise SystemExit("Historical baseline changed")
    if not all(
        r["aligned_batch"]["passed"]
        and (args.preserve_batch or r["aligned_single"]["passed"])
        for r in data["run"]["trials"]
    ):
        raise SystemExit("One or more comparisons exceeded the limit")


if __name__ == "__main__":
    main()
