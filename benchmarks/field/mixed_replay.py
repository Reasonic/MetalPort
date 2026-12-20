"""Run mixed-length decoder checks on pinned MPS checkpoints."""

import argparse
from dataclasses import asdict
from hashlib import sha256
import os
from pathlib import Path
import time

import torch
import transformers
from tokenizers import Tokenizer

from metalport.benchmark import runtime_info
from metalport.graph import capture_decoder
from metalport.runtime import Unsupported
from .bf16_replay import CASES, TEXT, sha, write
from .cache_decode import LOCK, MODERN, load

CAPACITY = 192
STEPS = 64


def pack(rows, left, extra=0):
    """Pad either side with deliberately invalid token IDs."""
    width = max(row.size(1) for row in rows) + extra
    ids = torch.full((len(rows), width), -33, dtype=torch.long, device="mps")
    for i, x in enumerate(rows):
        n = x.size(1)
        j = width - n if left[i] else 0
        ids[i, j : j + n] = x[0]
    return ids, ids != -33


def inspect_cache(net, session, rows):
    elements = 0
    bad = []
    h = [sha256(), sha256()]
    for i, (state, tokens) in enumerate(zip(session._rows, rows, strict=True)):
        result = net(input_ids=tokens, use_cache=True, return_dict=True)
        past = result.cache if MODERN else result.past_key_values
        past = getattr(past, "self_attention_cache", past)
        gold = torch.stack(
            [torch.stack((layer.keys, layer.values)) for layer in past.layers]
        ).cpu()
        live = state.bank[..., : tokens.size(1), :].contiguous().cpu()
        assert live.shape == gold.shape and live.dtype == gold.dtype == net.dtype
        assert live.isfinite().all() and gold.isfinite().all()
        elements += live.numel()
        for digest, t in zip(h, (live, gold)):
            digest.update(bytes.fromhex(sha(t)))
        if not torch.equal(live, gold):
            bad.append(i)
    return dict(
        elements=elements,
        bad=bad,
        state_sha256=h[0].hexdigest(),
        reference_sha256=h[1].hexdigest(),
    )


def run(net, session, rows, steps):
    totals = dict(positions=0, exact=0, choices=0, worst=0.0, paused=0)
    failures = []
    digest = [sha256(), sha256()]
    caches = []
    original = [sha(x) for x in rows]
    start = list(x.size(1) for x in rows)
    inc, refresh = session.incremental, session.refreshes
    active = []
    prior = None
    for t in range(steps + 1):
        if t == 0:
            ids, mask = pack(rows, (True, False, True, False), extra=3)
            scores = session.prefill(ids, attention_mask=mask)
            ids.fill_(-99)
        else:
            flags = [(t + i) % 4 != 0 for i in range(4)]
            # Each step freezes a different row and keeps its previous result.
            active.append(flags.index(False))
            column = prior.argmax(-1, keepdim=True)
            for i, advance in enumerate(flags):
                if advance:
                    rows[i] = torch.cat((rows[i], column[i : i + 1]), 1)
                else:
                    column[i] = -42
            scores = session.step(column, torch.tensor(flags, device="mps"))
            column.zero_()
            held = active[-1]
            assert torch.equal(scores[held], prior[held])
            totals["paused"] += 1
        assert session.lengths == tuple(r.size(1) for r in rows)
        assert scores.dtype == net.dtype and scores.shape == (4, net.config.vocab_size)
        assert all(torch.equal(r.ids, x) for r, x in zip(session._rows, rows))
        prior = scores.clone()
        for i, ids in enumerate(rows):
            if t and i == active[-1]:
                continue
            ref = net(input_ids=ids, use_cache=False, return_dict=True).logits[:, -1]
            s = scores[i : i + 1]
            assert ref.dtype == s.dtype and ref.device == s.device
            actual, expected = s.cpu(), ref.cpu()
            assert actual.isfinite().all() and expected.isfinite().all()
            for h, x in zip(digest, (actual, expected)):
                h.update(bytes.fromhex(sha(x)))
            same = torch.equal(actual, expected)
            totals["exact"] += int(same)
            totals["positions"] += 1
            totals["choices"] += int(torch.equal(ref.argmax(-1), s.argmax(-1)))
            if not same:
                diff = float(
                    (actual.float() - expected.float()).norm()
                    / expected.float().norm().clamp_min(1e-8)
                )
                totals["worst"] = max(totals["worst"], diff)
                if len(failures) < 5:
                    failures.append([t, i, ids.shape[1], diff])
        scores.zero_()
        if t in (0, steps // 2, steps):
            caches.append(
                dict(
                    step=t, lengths=session.lengths, **inspect_cache(net, session, rows)
                )
            )
            print(
                "progress",
                t,
                totals,
                "cache",
                caches[-1]["bad"],
                failures[:1],
                flush=True,
            )
    return dict(
        inputs=original,
        start=start,
        steps=steps,
        paused_rows=active,
        history=[sha(x) for x in rows],
        end=session.lengths,
        incremental=session.incremental - inc,
        refresh=session.refreshes - refresh,
        scores_sha256=digest[0].hexdigest(),
        reference_sha256=digest[1].hexdigest(),
        failures=failures,
        caches=caches,
        **totals,
    )


def lifecycle(net, session):
    """Fork, reorder, pause at the capacity limit and refill a retired row."""

    def ids(a, n):
        return torch.arange(a, a + n, device="mps", dtype=torch.long)[None]

    rows = [ids(10, 1), ids(27, 6), ids(50, 17), ids(100, session.capacity - 1)]
    counts = []

    def check(label, y):
        assert session.lengths == tuple(x.size(1) for x in rows)
        assert y.isfinite().all()
        ref = torch.cat(
            [
                net(input_ids=x, use_cache=False, return_dict=True).logits[:, -1]
                for x in rows
            ]
        )
        entry = dict(
            label=label,
            lengths=session.lengths,
            exact=int((ref == y).all(-1).sum().item()),
            choices=int((ref.argmax(-1) == y.argmax(-1)).sum().item()),
            cache=inspect_cache(net, session, rows),
        )
        counts.append(entry)
        print(
            label, entry["lengths"], entry["exact"], entry["cache"]["bad"], flush=True
        )

    check("start", session.prefill(*pack(rows, (True, True, False, False), extra=4)))

    def advance(label, flags):
        tokens = ids(19, len(rows)).T.contiguous()
        for i, on in enumerate(flags):
            if on:
                rows[i] = torch.cat((rows[i], tokens[i : i + 1]), 1)
            else:
                tokens[i] = -100
        check(label, session.step(tokens, torch.tensor(flags)))

    advance("limit", [True] * 4)
    for failure in ("overflow", "late_index"):
        old = [
            (r.bank.clone(), r.bank.data_ptr(), r.ids.clone(), r.scores.clone())
            for r in session._rows
        ]

        def counters():
            return (
                session.incremental,
                session.refreshes,
                session._plan._prefill.replays,
                session._plan._decode.replays,
            )

        prior = counters()
        try:
            if failure == "overflow":
                session.step(ids(44, 4).T)
            else:
                session.step(
                    torch.tensor([[3], [5], [-1], [-1]], device="mps"),
                    torch.tensor([1, 1, 1, 0]),
                )
        except Unsupported:
            pass
        else:
            raise AssertionError("invalid update accepted")
        assert counters() == prior
        for state, (bank, ptr, tokens, scores) in zip(session._rows, old, strict=True):
            assert state.bank.data_ptr() == ptr and torch.equal(state.bank, bank)
            assert torch.equal(state.ids, tokens) and torch.equal(state.scores, scores)
    advance("retry", [True, False, True, False])
    order = [2, 0, 2, 1]
    rows = [rows[i] for i in order]
    check("fork", session.select_rows(order))
    assert len({r.bank.data_ptr() for r in session._rows}) == 4
    advance("split", [True] * 4)
    rows[1], rows[3] = ids(55, 11), ids(80, 3)
    check(
        "refill",
        session.prefill(*pack([rows[3], rows[1]], (True, False)), replace_rows=(3, 1)),
    )
    rows = rows[1:3]
    check("shrink", session.select_rows((1, 2)))
    return dict(checks=counts, rollback=["overflow", "late_index"])


def boundary(net, args, impl):
    """Teacher force independent rows across 64, 128 and 256 live tokens."""
    session = capture_decoder(net, 264, max_batch=4, mixed_lengths=True)
    gen = torch.Generator().manual_seed(814)
    rows = [
        torch.randint(3, min(30000, net.config.vocab_size), (1, n), generator=gen).to(
            "mps"
        )
        for n in (9, 61, 125, 253)
    ]
    tests = []
    for step in range(13):
        if step == 0:
            y = session.prefill(*pack(rows, (True, False, True, False), 5))
        else:
            z = torch.randint(3, 1000, (4, 1), generator=gen).to("mps")
            flags = torch.tensor([(step + i) % 5 != 0 for i in range(4)])
            for i, k in enumerate(flags):
                if k:
                    rows[i] = torch.cat((rows[i], z[i : i + 1]), dim=1)
                else:
                    z[i] = -33
            y = session.step(z, flags)
        ref = torch.cat(
            [
                net(input_ids=x, use_cache=False, return_dict=True).logits[:, -1]
                for x in rows
            ]
        )
        assert ref.dtype == y.dtype == net.dtype and ref.shape == y.shape
        assert ref.isfinite().all() and y.isfinite().all()
        assert session.lengths == tuple(r.size(1) for r in rows)
        exact = (y == ref).all(-1).tolist()
        caches = (
            inspect_cache(net, session, rows)
            if step in (0, 5, 12) or not all(exact)
            else {}
        )
        print(step, session.lengths, exact, caches.get("bad"), flush=True)
        tests.append(
            dict(
                step=step,
                lengths=session.lengths,
                exact=exact,
                scores=sha(y),
                reference=sha(ref),
                history=[sha(x) for x in rows],
                cache=caches,
            )
        )
    write(
        args.output,
        dict(
            software=runtime_info(torch),
            transformers=transformers.__version__,
            name=args.name,
            revision=LOCK[args.name]["revision"],
            weights_sha256=LOCK[args.name]["weights_sha256"],
            implicit_fallback=False,
            dtype=args.dtype,
            impl=impl,
            capacity=session.capacity,
            incremental=session.incremental,
            refresh=session.refreshes,
            alignment=asdict(session._plan.alignment),
            checks=tests,
        ),
    )
    if not all(all(t["exact"]) and not t["cache"].get("bad") for t in tests):
        raise SystemExit("Non-exact boundary score or cache")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("name", choices=sorted(CASES))
    parser.add_argument("dtype", choices=("float32", "bfloat16"))
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--boundary",
        action="store_true",
        help="Use synthetic token rows crossing 256 instead of the text panel",
    )
    args = parser.parse_args()
    if (
        not __debug__
        or os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") != "0"
        or not torch.backends.mps.is_available()
        or args.output.exists()
    ):
        parser.error(
            "Use assertions, MPS, PYTORCH_ENABLE_MPS_FALLBACK=0 and a new output path"
        )
    torch.set_num_threads(1)
    name = args.name
    path = args.root / name
    dtype = getattr(torch, args.dtype)
    impl = CASES[name]["impl"]
    net = load(path, name, dtype, impl)
    assert net.dtype == dtype and net.config._attn_implementation == impl
    if args.boundary:
        return boundary(net, args, impl)
    tok = Tokenizer.from_file(str(path / "tokenizer.json"))
    rows = [torch.tensor([tok.encode(p).ids], device="mps") for p in TEXT]
    start = time.monotonic()
    session = capture_decoder(net, CAPACITY, max_batch=4, mixed_lengths=True)
    torch.mps.synchronize()
    duration = time.monotonic() - start
    results = run(net, session, rows, STEPS)
    changes = lifecycle(net, session)
    passed = (
        results["exact"] == results["choices"] == results["positions"]
        and all(not c["bad"] for c in results["caches"])
        and all(
            c["exact"] == c["choices"] == len(c["lengths"]) and not c["cache"]["bad"]
            for c in changes["checks"]
        )
    )
    write(
        args.output,
        dict(
            software=runtime_info(torch),
            transformers=transformers.__version__,
            name=name,
            dtype=args.dtype,
            impl=impl,
            implicit_fallback=False,
            capacity=CAPACITY,
            revision=LOCK[name]["revision"],
            weights_sha256=LOCK[name]["weights_sha256"],
            capture_s=duration,
            elapsed_s=time.monotonic() - start,
            passed=passed,
            alignment=asdict(session._plan.alignment),
            mixed=results,
            lifecycle=changes,
        ),
    )
    if not passed:
        raise SystemExit("Non-exact score or cache")


if __name__ == "__main__":
    main()
