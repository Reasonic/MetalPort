"""Measure opt-in grouped BF16 decode against serial and independent full prefixes."""

import argparse
from pathlib import Path
import json, time, statistics
import os
import torch
from metalport.graph import capture_decoder
from metalport.benchmark import runtime_info
from .cache_decode import LOCK, load
from .mixed_replay import inspect_cache


def run(net, grouped, steps):
    plan = capture_decoder(net, 96, max_batch=4, mixed_lengths=True, grouped=grouped)
    tokens = torch.arange(4 * 40, device="mps").reshape(4, 40) + 5
    data = torch.randint(
        10, 1000, (steps, 4, 1), generator=torch.Generator().manual_seed(411)
    ).to("mps")
    times = []
    scores = []
    peak = 0
    for repeat in range(4):
        plan.prefill(tokens)
        calls = plan._plan._decode.replays + plan._plan._prefill.replays
        packed = plan.group_calls
        torch.mps.synchronize()
        start = time.perf_counter()
        for col in data:
            out = plan.step(col)
            if repeat == 0:
                scores.append(out)
                peak = max(peak, torch.mps.current_allocated_memory())
        torch.mps.synchronize()
        if repeat:
            times.append(time.perf_counter() - start)
        calls = plan._plan._decode.replays + plan._plan._prefill.replays - calls
        if repeat:
            assert calls == steps * (1 if plan.grouped else 4)
            assert plan.group_calls - packed == steps * int(plan.grouped)
    rows = list(tokens.split(1))
    exact = 0
    caches = []
    plan.prefill(tokens)
    for i, col in enumerate(data):
        live = plan.step(col)
        assert torch.equal(live, scores[i])
        rows = [torch.cat((x, c), 1) for x, c in zip(rows, col.split(1))]
        ref = torch.cat([net(input_ids=x, use_cache=False).logits[:, -1] for x in rows])
        assert ref.isfinite().all() and live.isfinite().all()
        exact += int((live == ref).all(-1).sum())
        caches.append(inspect_cache(net, plan, rows))
    return dict(
        requested_grouping=grouped,
        grouped=plan.grouped,
        fallback=plan.group_fallback,
        times=times,
        throughput=4 * steps / statistics.median(times),
        calls=calls,
        peak_sampled_allocated=peak,
        exact=exact,
        positions=4 * steps,
        caches=caches,
        passed=exact == 4 * steps and all(not c["bad"] for c in caches),
    )


def paired(net):
    plan = capture_decoder(net, 64, max_batch=2, mixed_lengths=True)
    plan.capture_pairs()
    ids = torch.tensor([[-1, 3, -1, 4, 5, -1], [6, 7, 8, 9, -1, 10]], device="mps")
    mask = ids != -1
    rows = [x[m][None] for x, m in zip(ids, mask)]
    plan.prefill_compact(ids, mask, mask.long().cumsum(-1) - 1)
    reports = []

    def measure(out):
        ref = torch.cat([net(input_ids=x, use_cache=False).logits[:, -1] for x in rows])
        cache = inspect_cache(net, plan, rows)
        assert torch.equal(out, ref) and ref.isfinite().all() and not cache["bad"]
        reports.append(dict(lengths=plan.lengths, **cache))

    for i in range(8):
        step = torch.tensor([[21 + i], [53 - i]], device="mps")
        rows = [torch.cat((x, y), 1) for x, y in zip(rows, step.split(1))]
        measure(plan.step(step))
    assert plan._pair.replays == 8
    return dict(steps=8, paired_calls=plan._pair.replays, passed=True, checks=reports)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("model")
    p.add_argument("out", type=Path)
    p.add_argument("--pairs", action="store_true")
    args = p.parse_args()
    if (
        not __debug__
        or os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") != "0"
        or args.out.exists()
    ):
        p.error("Require assertions, fallback disabled and a fresh output")
    torch.set_num_threads(1)
    net = load(args.root / args.model, args.model, torch.bfloat16, "sdpa")
    if args.pairs:
        args.out.write_text(
            json.dumps(
                dict(
                    software=runtime_info(torch),
                    model=args.model,
                    weights=LOCK[args.model]["weights_sha256"],
                    report=paired(net),
                ),
                indent=2,
            )
        )
        return
    rows = []
    for grouped in (False, True):
        r = run(net, grouped, 12)
        rows.append(r)
        print(
            "grouped" if r["grouped"] else "serial",
            r["exact"],
            r["throughput"],
            r["passed"],
            r["fallback"] or "",
            flush=True,
        )
    with args.out.open("x") as f:
        json.dump(
            dict(
                software=runtime_info(torch),
                model=args.model,
                weights=LOCK[args.model]["weights_sha256"],
                implicit_fallback=False,
                rows=rows,
            ),
            f,
            indent=2,
        )
    if not all(r["passed"] for r in rows):
        raise SystemExit("Mismatch")


if __name__ == "__main__":
    main()
