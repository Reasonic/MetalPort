"""Measure independent decoder changes against the previous release."""

import argparse
from contextlib import ExitStack
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
from statistics import median
from unittest.mock import patch

import torch
import metalport.linear_cache as lc
from metalport import infer_paged
from metalport.compiler import decode
from metalport.benchmark import runtime_info
from validation.round129.decode import cache_digest
from validation.round130.compare import prepare, step, SIZES
from validation.round132.compare import load, control


def identity(fn):
    return fn


def variant(base):
    source = Path(lc.__file__).with_suffix(".metal").read_text()
    assert source.count("109u") == 2

    @lru_cache(None)
    def library(biased, batch):
        return torch.mps.compile_shader(
            f"#define BATCH {batch}\n#define WITH_BIAS {int(biased)}\n"
            + source.replace("109u", f"{base}u")
        )

    return library


@torch.inference_mode()
def run(name, folder):
    old, _ = control(folder)
    shader = load(folder, "infer_paged.py", "metalport._old_attention")
    _, model, cache, seed, flash, root, previous, _ = prepare(name)
    # Each variant changes one component relative to the complete path.
    variants = [
        "all",
        "wide_window",
        "higher_window",
        "lower_window",
        "no_small",
        "old_tile",
        "no_rotary",
        "no_norm",
    ]
    if not flash:
        variants = variants[:4]
    results = {}
    for label in variants:
        with ExitStack() as stack:
            base = {"wide_window": 111, "higher_window": 110, "lower_window": 108}.get(
                label, 109
            )
            stack.enter_context(patch.object(lc, "_library", variant(base)))
            if label == "no_small":
                # Keep the old size guard, with exactly the same new exponent window.
                pack = old()
                module = old.__mro__[1].linear.__globals__
                stack.enter_context(patch.dict(module, {"_library": lc._library}))
            else:
                pack = lc.LinearCache()
            if label == "old_tile":
                stack.enter_context(
                    patch.object(infer_paged, "_library", shader._library)
                )
            if label == "no_rotary":
                stack.enter_context(
                    patch.object(decode, "_wrap_rope", lambda fn, half: fn)
                )
            if label == "no_norm":
                stack.enter_context(patch.object(decode, "_wrap_norm", identity))
            times = []
            for trial in range(6):
                ms, scores, prefix, calls = step(model, cache, seed, pack, flash, root)
                assert (
                    hashlib.sha256(scores.numpy().tobytes()).hexdigest()
                    == previous["logits_sha256"]["packed"]
                )
                if trial in (0, 5):
                    assert cache_digest(prefix) == previous["cache_sha256"]["packed"]
                if trial:
                    times.append(ms)
                else:
                    first = calls
                del prefix
            results[label] = dict(
                samples_ms=times,
                median_ms=median(times),
                extra_bytes=pack.nbytes,
                wide_retries=first.get("linear/wide_retry", 0),
                packed=calls["linear/packed"],
                norm=calls.get("compiler/decode_norm", 0),
                rotary=calls.get("compiler/decode_rotary", 0),
            )
            print(name, label, round(median(times), 3), flush=True)
            pack.clear()
    return dict(
        model=name,
        software=runtime_info(torch),
        chip=torch.backends.mps.get_name(),
        checkpoint=previous["checkpoint"],
        context=SIZES[name],
        exact=True,
        variants=results,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=SIZES)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if (
        not __debug__
        or args.out.exists()
        or os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") != "0"
    ):
        parser.error("Use a fresh file, enable assertions and disable fallback")
    torch.set_num_threads(1)
    result = run(args.model, args.baseline)
    with args.out.open("x") as f:
        json.dump(result, f, allow_nan=False, indent=2)
        f.write("\n")
