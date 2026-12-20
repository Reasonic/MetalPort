"""Reproduce the twelve BF16 continuity failures and check aligned replay on MPS."""

import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import time

import torch
import transformers
from safetensors.torch import load_file, save_file

from metalport.benchmark import runtime_info
from .cache_decode import Decoder, LOCK, MODERN, causal_mask, compare, load

SOURCE = (
    Path(__file__).resolve().parents[2]
    / "evidence/field/continuity/decode-controls.json"
)
CASES = {
    r["name"]: r
    for r in json.loads(SOURCE.read_bytes())["rows"]
    if not r["passed"] and r["dtype"] == "bfloat16"
}
DTYPE = torch.bfloat16


def sha(tensor):
    return hashlib.sha256(
        tensor.cpu().contiguous().view(torch.uint8).numpy()
    ).hexdigest()


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def dimensions(case, i):
    return 1 + i % 3, (7 + 11 * i) % (case["capacity"] - case["steps"] - 2) + 2


def make_trace(net, case, root):
    """Keep the original fixed-cache driver, including its disagreements."""
    cfg = net.config
    cap = case["capacity"]
    width = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    groups = (
        1
        if getattr(cfg, "multi_query", False)
        else getattr(cfg, "num_key_value_heads", cfg.num_attention_heads)
    )
    decoder = Decoder(net, cap, case["weights"]).eval()
    torch.manual_seed(case["seed"])
    rows = []
    for i in range(case["trials"]):
        b, n = dimensions(case, i)
        tokens = ids = torch.randint(10, cfg.vocab_size, (b, n), device="mps")
        bank = torch.zeros(
            cfg.num_hidden_layers, 2, b, groups, cap, width, dtype=DTYPE, device="mps"
        )
        errors = []
        choices = 0
        reference_choices = []
        scores = []
        for j in range(case["steps"] + 1):
            end = n + j
            pos = torch.arange(end - tokens.size(1), end, device="mps")
            mask = causal_mask(pos, b, cap, DTYPE)
            cached = decoder(tokens, pos, mask, bank)[0][:, -1]
            ref = net(input_ids=ids, use_cache=False, return_dict=True).logits[:, -1]
            assert cached.dtype == ref.dtype == DTYPE
            assert cached.isfinite().all() and ref.isfinite().all()
            tokens = cached.argmax(-1, keepdim=True)
            reference_choices.append(ref.argmax(-1, keepdim=True).cpu())
            choices += int((tokens.cpu() == reference_choices[-1]).sum())
            errors.append(compare(cached, ref))
            scores.append(ref.contiguous().cpu())
            ids = torch.cat((ids, tokens), 1)
        gold = torch.stack(scores)
        dest = root / f"{i}.safetensors"
        assert not dest.exists()
        save_file({"ids": ids.cpu(), "gold": gold}, dest)
        row = dict(
            batch=b,
            prompt=n,
            choices=choices,
            positions=b * len(errors),
            worst=max(errors),
            worst_step=errors.index(max(errors)),
            trace_sha256=file_hash(dest),
            input_sha256=sha(ids[:, :n]),
            history_sha256=sha(ids),
            replay_history_sha256=sha(ids[:, :-1]),
            reference_choice_sha256=sha(torch.cat(reference_choices, 1)),
            reference_sha256=sha(gold),
        )
        rows.append(row)
        print(i, b, n, choices, row["worst"], flush=True)
    matched = sum(r["choices"] for r in rows)
    worst = max(r["worst"] for r in rows)
    return dict(
        rows=rows,
        matched=matched,
        worst=worst,
        reproduced=(
            matched == case["oracle_matched"] and worst == case["oracle_error"]
        ),
    )


def last_cache(net, plan, history, scores):
    """Inspect the entire live cache against a new unwrapped forward."""
    result = net(input_ids=history, use_cache=True, return_dict=True)
    past = result.cache if MODERN else result.past_key_values
    # Some decoder-only wrappers return an encoder/decoder container.
    # These tests supply no encoder state and inspect all self-attention layers.
    past = getattr(past, "self_attention_cache", past)
    expected = torch.stack(
        [torch.stack((layer.keys, layer.values)) for layer in past.layers]
    )
    state = plan._bank[..., : history.size(1), :].contiguous()
    assert state.shape == expected.shape and state.dtype == expected.dtype == DTYPE
    actual = state.cpu()
    ref = expected.cpu()
    assert actual.isfinite().all() and ref.isfinite().all()
    return dict(
        layers=len(past.layers),
        elements=ref.numel(),
        equal=torch.equal(actual, ref),
        reference_sha256=sha(ref),
        state_sha256=sha(actual),
        logits_equal=torch.equal(result.logits[:, -1].cpu(), scores),
    )


def replay_trial(plan, net, ids, steps, limit, trace=None):
    """The replay path sees one token at a time and never sees reference scores."""
    b, n = ids.shape
    assert n + steps <= plan.capacity
    initial = sha(ids)
    errors = []
    exact = matched = 0
    refresh = []
    decisions = []
    reference = []
    timers = []
    selected = None
    begin = plan.incremental
    old = plan.refreshes
    for j in range(steps + 1):
        if j:
            token = (
                trace["ids"][:, n + j - 1 : n + j].to("mps")
                if trace is not None
                else selected
            )
            ids = torch.cat((ids, token), dim=1)
        before = plan.refreshes
        torch.mps.synchronize()
        t = time.perf_counter()
        logits = plan.step(token) if j else plan.prefill(ids)
        torch.mps.synchronize()
        timers.append((time.perf_counter() - t) * 1000)
        if plan.refreshes != before:
            refresh.append(n + j)
        assert plan.length == n + j
        if trace is None:
            ref = (
                net(input_ids=ids, use_cache=False, return_dict=True)
                .logits[:, -1]
                .contiguous()
                .cpu()
            )
        else:
            ref = trace["gold"][j]
        scores = logits.cpu()
        assert scores.shape == ref.shape == (b, net.config.vocab_size)
        assert scores.dtype == ref.dtype == DTYPE
        assert scores.isfinite().all() and ref.isfinite().all()
        exact += int((scores == ref).all(-1).sum())
        # Use the original per-batch FP32 relative norm on MPS for differences.
        errors.append(
            0.0 if torch.equal(scores, ref) else compare(logits, ref.to("mps"))
        )
        selected = logits.argmax(-1, keepdim=True)
        decisions.append(selected.cpu())
        reference.append(ref.to("mps").argmax(-1, keepdim=True).cpu())
        matched += int((decisions[-1] == reference[-1]).sum())
    incremental = plan.incremental - begin
    assert incremental + len(refresh) == steps and len(refresh) == plan.refreshes - old
    assert refresh == [
        length for length in plan.alignment.refresh if n < length <= n + steps
    ]
    positions = b * (steps + 1)
    row = dict(
        batch=b,
        prompt=n,
        steps=steps,
        positions=positions,
        exact=exact,
        matched=matched,
        worst=max(errors),
        worst_step=errors.index(max(errors)),
        refresh=refresh,
        incremental=incremental,
        input_sha256=initial,
        history_sha256=sha(ids),
        decision_sha256=sha(torch.cat(decisions, dim=1)),
        reference_choice_sha256=sha(torch.cat(reference, dim=1)),
        prefill_ms=timers[0],
        append_ms=sum(timers[1:]),
        passed=matched == positions and max(errors) < limit,
    )
    if trace is not None:
        assert torch.equal(ids.cpu(), trace["ids"][:, :-1])
    else:
        row["cache"] = last_cache(net, plan, ids, scores)
    return row


TEXT = (
    "Explain in plain English why the Moon sometimes appears during the day.",
    'def remove_duplicates(values):\n    """Keep the original order."""\n',
    "日本語で短い物語を書いてください。雨上がりの海辺で",
    "ช่วยแนะนำสถานที่ท่องเที่ยวในเชียงใหม่สำหรับครอบครัว",
)


def inspect_states(plan, net, tokenizer):
    """Check every live row, including rows written before each refresh."""
    from .causal_state import TEXT as passage

    ids = tokenizer.encode(passage).ids[:120]
    assert len(ids) == 120
    inputs = torch.tensor(ids, device="mps", dtype=torch.long).view(3, 40)
    for b in (1, 2, 3):
        start, old = plan.incremental, plan.refreshes
        unequal_state = []
        unequal_scores = []
        elements = 0
        hashes = [hashlib.sha256(), hashlib.sha256()]
        for n in range(1, 41):
            prefix = inputs[:b, :n].contiguous()
            token = prefix[:, -1:]
            current = plan.prefill(token) if n == 1 else plan.step(token)
            assert (
                plan.length == n and current.dtype == DTYPE and current.isfinite().all()
            )
            result = last_cache(net, plan, prefix, current.cpu())
            elements += result["elements"]
            for h, key in zip(hashes, ("state_sha256", "reference_sha256")):
                h.update(bytes.fromhex(result[key]))
            if not result["equal"]:
                unequal_state.append(n)
            if not result["logits_equal"]:
                unequal_scores.append(n)
        print("states", b, elements, unequal_state, unequal_scores, flush=True)
        yield dict(
            batch=b,
            prefixes=40,
            elements=elements,
            input_sha256=sha(inputs[:b]),
            state_sha256=hashes[0].hexdigest(),
            reference_sha256=hashes[1].hexdigest(),
            different_cache=unequal_state,
            different_logits=unequal_scores,
            incremental=plan.incremental - start,
            refreshes=plan.refreshes - old,
            passed=not unequal_state and not unequal_scores,
        )


def recovery(plan, net):
    """Retry a refresh, an incremental append and a batch resize after writes."""
    from unittest.mock import patch

    def verify(scores):
        result = last_cache(net, plan, plan._history, scores.cpu())
        assert result["equal"] and result["logits_equal"]
        return result

    def retry(program, action):
        before = plan._bank.clone()
        pointer = plan._bank.data_ptr()
        history = plan._history.clone()
        counters = plan.incremental, plan.refreshes
        schedule = plan.alignment
        forward = program.forward

        class Interrupted(RuntimeError):
            pass

        def abort(*args):
            forward(*args)
            if plan._bank.size() == before.size():
                assert not torch.equal(plan._bank, before)
            else:
                assert plan._bank.count_nonzero().item()
            raise Interrupted

        try:
            with patch.object(program, "forward", abort):
                action()
        except Interrupted:
            pass
        else:
            raise AssertionError("Missed injected failure")
        assert plan._bank.data_ptr() == pointer and torch.equal(before, plan._bank)
        assert torch.equal(history, plan._history)
        assert (
            plan.incremental,
            plan.refreshes,
        ) == counters and plan.alignment is schedule
        return verify(action())

    for kind in ("refresh", "append", "resize"):
        if kind == "resize":
            prompt = torch.arange(10, 55, device="mps").view(3, 15)
            result = retry(plan._prefill.program, lambda: plan.prefill(prompt))
        else:
            full = kind == "refresh"
            n = next(
                n for n in range(4, 48) if (n in plan._alignments[1].refresh) == full
            )
            prompt = torch.arange(20, 20 + 2 * (n - 1), device="mps").view(2, -1)
            verify(plan.prefill(prompt))
            graph = plan._prefill if full else plan._decode
            column = torch.tensor([[99], [101]], device="mps")
            result = retry(graph.program, lambda: plan.step(column))
        print(kind, plan.length, "recovered", flush=True)
        yield dict(
            kind=kind,
            length=plan.length,
            batch=plan._history.size(0),
            cache=result,
            passed=True,
        )


def timing(plan, net, case, root):
    """Warm up each shape, then rotate the order on the same fixed prefixes."""
    cfg = net.config
    cap = case["capacity"]
    heads = cfg.num_attention_heads
    groups = (
        1
        if getattr(cfg, "multi_query", False)
        else (getattr(cfg, "num_key_value_heads", None) or heads)
    )
    dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // heads
    decoder = Decoder(net, cap, case["weights"]).eval()
    base = json.loads((root / "baseline.json").read_bytes())
    assert base["case"] == case["seed"] and base["reproduced"]
    for trial in (0, 2):
        row = base["rows"][trial]
        path = root / f"{trial}.safetensors"
        assert file_hash(path) == row["trace_sha256"]
        trace = load_file(path)
        b, n = dimensions(case, trial)
        ids = trace["ids"].to("mps")
        bank = torch.zeros(
            cfg.num_hidden_layers, 2, b, groups, cap, dim, device="mps", dtype=DTYPE
        )

        def measure(kind):
            bank.zero_()
            elapsed = 0
            matched = exact = 0
            for j, ref in enumerate(trace["gold"]):
                end = n + j
                prefix = ids[:, :end].contiguous()
                token = prefix[:, -1:].contiguous() if j else prefix
                torch.mps.synchronize()
                start = time.perf_counter_ns()
                if kind == "full":
                    out = (
                        net(input_ids=prefix, use_cache=False, return_dict=True)
                        .logits[:, -1]
                        .clone()
                    )
                elif kind == "aligned":
                    out = plan.step(token) if j else plan.prefill(token)
                else:
                    pos = torch.arange(end - token.size(1), end, device="mps")
                    mask = causal_mask(pos, b, cap, DTYPE)
                    out = decoder(token, pos, mask, bank)[0][:, -1].clone()
                torch.mps.synchronize()
                duration = time.perf_counter_ns() - start
                if j:
                    elapsed += duration
                scores = out.cpu()
                assert (
                    scores.dtype == DTYPE
                    and scores.shape == ref.shape
                    and scores.isfinite().all()
                )
                exact += int((scores == ref).all(-1).sum())
                matched += int((out.argmax(-1) == ref.to("mps").argmax(-1)).sum())
            if kind == "cached":
                assert matched == row["choices"]
            else:
                assert exact == matched == row["positions"]
            return dict(
                kind=kind,
                mean_ms=elapsed / 1e6 / case["steps"],
                exact=exact,
                matched=matched,
            )

        modes = ["cached", "aligned", "full"]
        for kind in modes:
            measure(kind)
        rounds = []
        for i in range(3):
            result = [measure(kind) for kind in modes[i:] + modes[:i]]
            rounds.append(result)
            print(
                "timing",
                b,
                i,
                [(r["kind"], round(r["mean_ms"], 3)) for r in result],
                flush=True,
            )
        yield dict(
            trial=trial,
            batch=b,
            prompt=n,
            trace_sha256=row["trace_sha256"],
            rounds=rounds,
        )


def evaluate(args, case, net, root, report):
    from metalport.graph import capture_decoder
    from tokenizers import Tokenizer

    start = time.monotonic()
    cap = case["capacity"] if args.mode != "text" else 160
    if args.mode == "recovery":
        cap = 48
    plan = (
        capture_decoder(net, cap)
        if args.mode == "text"
        else capture_decoder(net, cap, max_batch=3)
    )
    torch.mps.synchronize()
    report.update(
        capture_s=time.monotonic() - start,
        capacity=cap,
        schedules=[asdict(x) for x in plan._alignments],
    )

    def run(kind, i, ids, steps, trace=None):
        row = replay_trial(plan, net, ids, steps, case["limit"], trace)
        report.setdefault(kind, []).append(row)
        print(
            kind,
            i,
            row["exact"],
            row["matched"],
            row["positions"],
            row["worst"],
            len(row["refresh"]),
            row.get("cache", {}).get("equal"),
            flush=True,
        )

    if args.mode == "check":
        baseline = json.loads((root / "baseline.json").read_bytes())
        assert baseline["reproduced"] and baseline["case"] == case["seed"]
        assert baseline["weights_sha256"] == report["weights_sha256"]
        assert (
            baseline["matched"] == case["oracle_matched"]
            and baseline["worst"] == case["oracle_error"]
        )
        report["baseline_sha256"] = file_hash(root / "baseline.json")
        for i, control in enumerate(baseline["rows"]):
            path = root / f"{i}.safetensors"
            assert file_hash(path) == control["trace_sha256"]
            trace = load_file(path)
            b, n = dimensions(case, i)
            ids = trace["ids"][:, :n].contiguous().to("mps")
            assert ids.size(0) == b and sha(ids) == control["input_sha256"]
            assert sha(trace["gold"]) == control["reference_sha256"]
            assert sha(trace["ids"]) == control["history_sha256"]
            run("replay", i, ids, case["steps"], trace)
            result = report["replay"][-1]
            assert result["history_sha256"] == control["replay_history_sha256"]
            assert (
                result["reference_choice_sha256"] == control["reference_choice_sha256"]
            )
            del trace
            run("generate", i, ids, case["steps"])
    elif args.mode == "recovery":
        report.update(steps=1, recovery=list(recovery(plan, net)))
    elif args.mode == "timing":
        report["baseline_sha256"] = file_hash(root / "baseline.json")
        report["timing"] = list(timing(plan, net, case, root))
    elif args.mode == "states":
        tokenizer = Tokenizer.from_file(str(args.root / args.model / "tokenizer.json"))
        report.update(steps=39, states=list(inspect_states(plan, net, tokenizer)))
    elif args.mode == "edges":
        # Exercise one-token prefill, the small/tiled transition and
        # appending right up to capacity, using independent prompt IDs.
        seed = case["seed"] + 10000
        report.update(steps=18, prompt_seed=seed)
        g = torch.Generator(device="cpu").manual_seed(seed)
        for i, b in enumerate((1, 2, 3, 3, 2, 1)):
            length = 1 if i < 3 else cap - report["steps"]
            ids = torch.randint(
                10, net.config.vocab_size, (b, length), generator=g, device="cpu"
            )
            run("edges", i, ids.to("mps"), report["steps"])
    else:
        tokenizer = Tokenizer.from_file(str(args.root / args.model / "tokenizer.json"))
        for i, prompt in enumerate(TEXT):
            ids = torch.tensor(
                [tokenizer.encode(prompt).ids], device="mps", dtype=torch.long
            )
            run("text", i, ids, 32)
    report.update(elapsed_s=time.monotonic() - start)
    write(args.output, report)
    for kind in ("replay", "generate", "text", "edges", "states"):
        for row in report.get(kind, []):
            if not row["passed"]:
                raise SystemExit("BF16 reference comparison failed")
            if "cache" in row and not (
                row["cache"]["equal"] and row["cache"]["logits_equal"]
            ):
                raise SystemExit("Fresh cache and aligned replay differ")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("traces", type=Path)
    parser.add_argument("model", choices=sorted(CASES))
    parser.add_argument(
        "mode",
        choices=("baseline", "check", "text", "edges", "states", "timing", "recovery"),
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    case = CASES[args.model]
    if (
        not __debug__
        or not torch.backends.mps.is_available()
        or os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") != "0"
        or (
            args.mode not in ("text", "states")
            and torch.__version__.split("+")[0] != case["torch"]
        )
        or (args.mode != "baseline" and (not args.output or args.output.exists()))
    ):
        parser.error(
            "Use the original PyTorch build, MPS, assertions and PYTORCH_ENABLE_MPS_FALLBACK=0"
        )
    torch.set_num_threads(1)
    root = args.traces / args.model
    net = load(args.root / args.model, args.model, DTYPE, case["impl"])
    assert net.config._attn_implementation == case["impl"]
    report = dict(
        software=runtime_info(torch),
        transformers=transformers.__version__,
        dtype="bfloat16",
        implicit_fallback=False,
        case=case["seed"],
        name=args.model,
        weights_sha256=LOCK[args.model]["weights_sha256"],
        revision=LOCK[args.model]["revision"],
        capacity=case["capacity"],
        impl=case["impl"],
        steps=32 if args.mode == "text" else case["steps"],
        limit=case["limit"],
        mode=args.mode,
    )
    start = time.monotonic()
    if args.mode == "baseline":
        root.mkdir(parents=True)
        result = make_trace(net, case, root)
        report.update(result, elapsed_s=time.monotonic() - start)
        write(root / "baseline.json", report)
        print(
            report["name"],
            result["matched"],
            result["worst"],
            result["reproduced"],
            flush=True,
        )
        assert result["reproduced"]
    else:
        evaluate(args, case, net, root, report)


if __name__ == "__main__":
    main()
