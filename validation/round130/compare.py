"""Compare fresh and warm linear caches against the v0.28 implementation."""

import argparse
import copy
import hashlib
import importlib.util
from itertools import permutations
import json
import os
from contextlib import nullcontext
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from tokenizers import Tokenizer
import transformers
from transformers import AutoModelForCausalLM

import metalport
from metalport.benchmark import runtime_info
from metalport.compiler import use_compiler
from metalport.linear_cache import LinearCache
from fetch_ports import DATA, LOCK, digest
from validation.round129.decode import cache_digest, check_story

SIZES = {"qwen": 4096, "qwen3": 2048, "llama": 1536, "gemma": 1024}
SOURCES = {
    "linear_cache.py": "395a2c15c8b1c9cc412f25cc6d26e3a7c72bac8d43793d264dc07fa393d0ebdf",
    "linear_cache.metal": "07fb01116d99ca1b1b8e4dfe10df479b04c0f885f0338bf8cedf3038c3776841",
}


def release_class(folder, sources=SOURCES):
    # Load only the two pinned files. Both variants use the same
    # Transformers model and the current placement and attention code.
    for name, sha in sources.items():
        if digest(folder / name, "sha256") != sha:
            raise ValueError(f"Unexpected baseline {name}")
    spec = importlib.util.spec_from_file_location(
        "metalport._baseline", folder / "linear_cache.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    class Release(module.LinearCache, LinearCache):
        if not hasattr(module.LinearCache, "finish_checks"):
            # v0.28 resolves every result immediately.
            def finish_checks(self):
                pass

    return Release


def step(model, cache, seed, pack, flash, folder):
    prefix = copy.deepcopy(cache)
    token = seed
    scores = []
    with (
        use_compiler(reserve_kv=True) if pack and flash else nullcontext(),
        metalport.enable("mps", root=folder, pack_linear=pack)
        if pack
        else nullcontext() as state,
    ):
        torch.mps.synchronize()
        t = perf_counter()
        for _ in range(8):
            out = model(
                input_ids=token,
                past_key_values=prefix,
                use_cache=True,
                logits_to_keep=1,
            )
            prefix = out.past_key_values
            scores.append(out.logits[:, -1])
            token = scores[-1].argmax(-1, keepdim=True)
        torch.mps.synchronize()
        elapsed = 1000 * (perf_counter() - t)
    return (
        elapsed,
        torch.stack(scores).cpu(),
        prefix,
        dict(state.counts) if pack else {},
    )


@torch.inference_mode()
def prepare(name):
    folder = DATA / name
    for file, info in LOCK[name]["files"].items():
        assert digest(folder / file, info["hash"]) == info["digest"]
    previous = json.loads(
        (
            Path(__file__).resolve().parents[2]
            / "evidence"
            / "round129"
            / f"{name}.json"
        ).read_text()
    )
    length = SIZES[name]
    tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
    prompt = "".join(f"Parcel {i} is on shelf {i % 79}.\n" for i in range(550))
    ids = (
        tokenizer.encode(prompt).ids[:length]
        + tokenizer.encode("Parcel", add_special_tokens=False).ids[:1]
    )
    x = torch.tensor([ids], device="mps")
    opts = dict(local_files_only=True, use_safetensors=True, dtype=torch.float32)
    native = (
        AutoModelForCausalLM.from_pretrained(folder, attn_implementation="sdpa", **opts)
        .eval()
        .to("mps")
    )
    cache = native(
        input_ids=x[:, :length], use_cache=True, logits_to_keep=1
    ).past_key_values
    flash = name != "gemma"
    with (
        use_compiler() if flash else nullcontext(),
        metalport.enable("mps", root=folder, pack_linear=True),
    ):
        model = (
            AutoModelForCausalLM.from_pretrained(
                folder,
                attn_implementation="flash_attention_2" if flash else "sdpa",
                **opts,
            )
            .eval()
            .cuda()
        )

    return native, model, cache, x[:, -1:], flash, folder, previous, tokenizer


@torch.inference_mode()
def run(
    name,
    release,
    *,
    sources=SOURCES,
    baseline="v028",
    candidate="batched",
    control=nullcontext,
    baseline_report=None,
):
    native, model, cache, seed, flash, folder, previous, tokenizer = prepare(name)
    length = SIZES[name]
    expected_bytes = previous["extra_bytes"]
    expected_count = previous["first_trial"]["packed"]["counts"]["linear/prepared"]
    if baseline_report is not None:
        expected_bytes = baseline_report["extra_bytes"]["compact"]
        expected_count = baseline_report["counts"]["compact_fresh"]["linear/prepared"]

    def create():
        return LinearCache(compact=False) if candidate == "batched" else LinearCache()

    configs = {"native": None, baseline: release, candidate: create}
    timings = {}
    counts = {}
    gold = None
    errors = {}
    hashes = {}
    sizes = {}
    caches = {}
    for trial, order in enumerate([tuple(configs), *permutations(configs)]):
        for mode in order:
            pack = configs[mode]() if configs[mode] else None
            for phase in ("fresh", "warm") if pack else ("warm",):
                label = f"{mode}_{phase}"
                with control() if mode == baseline else nullcontext():
                    ms, scores, prefix, calls = step(
                        model if pack else native, cache, seed, pack, flash, folder
                    )
                assert scores.isfinite().all() and prefix.get_seq_length() == length + 8
                if gold is None:
                    gold = scores
                err = float((scores - gold).norm() / gold.norm())
                errors[mode] = max(errors.get(mode, 0), err)
                assert err < 1e-4 and torch.equal(scores.argmax(-1), gold.argmax(-1))
                signature = hashlib.sha256(scores.numpy().tobytes()).hexdigest()
                assert (
                    previous["logits_sha256"]["packed" if pack else "native"]
                    == signature
                )
                hashes[mode] = signature
                if trial in (0, 6):
                    final = cache_digest(prefix)
                    assert (
                        previous["cache_sha256"]["packed" if pack else "native"]
                        == final
                    )
                    caches[mode] = final
                if pack:
                    if mode == baseline or candidate == "batched":
                        assert pack.nbytes == expected_bytes
                    assert 0 < pack.nbytes <= pack.limit
                    sizes[mode] = pack.nbytes
                    assert calls.get("linear/packed", 0) > 0
                    assert not calls.get("linear/reduction_mismatch", 0)
                    if phase == "fresh" and (
                        mode == baseline or candidate == "batched"
                    ):
                        assert calls["linear/prepared"] == expected_count
                        if mode == "batched":
                            assert calls["linear/check_batch"] == 1
                    elif phase == "warm":
                        assert not calls.get("linear/prepared")
                    counts[label] = calls
                print(trial, label, round(ms, 2), flush=True)
                if trial:
                    timings.setdefault(label, []).append(ms)
                del prefix
            if pack:
                pack.clear()
    medians = {k: median(v) for k, v in timings.items()}
    print(medians, flush=True)
    story = check_story(
        model, tokenizer, create(), folder, "reserve" if flash else "plain"
    )
    # Compare outputs directly. The v0.28 story reused a warm cache, whereas
    # this check deliberately includes first-use decisions on the new prompt.
    assert story["paths"] == previous["story"]["paths"]
    assert story["prompt_tokens"] == previous["story"]["prompt_tokens"]
    assert story["packed_calls"] > 0
    if candidate == "batched":
        assert (
            0
            <= previous["story"]["packed_calls"] - story["packed_calls"]
            <= counts["batched_fresh"]["linear/prepared"]
        )
    return dict(
        model=name,
        context=length,
        checkpoint=previous["checkpoint"],
        chip=torch.backends.mps.get_name(),
        software=runtime_info(torch),
        transformers=transformers.__version__,
        baseline=sources,
        dtype="float32",
        median_ms=medians,
        samples_ms=timings,
        counts=counts,
        extra_bytes=sizes,
        max_relative_l2=errors,
        logits_sha256=hashes,
        cache_sha256=caches,
        story_packed_calls=story["packed_calls"],
        story_sha256=story["paths"]["packed"]["logits_sha256"],
        story_cache_sha256=story["paths"]["packed"]["cache_sha256"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=SIZES)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if (
        not __debug__
        or os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") != "0"
        or args.out.exists()
    ):
        parser.error(
            "Enable assertions, disable MPS fallback and choose a fresh output file"
        )
    torch.set_num_threads(1)
    result = run(args.model, release_class(args.baseline))
    with args.out.open("x") as file:
        json.dump(result, file, indent=2, allow_nan=False)
        file.write("\n")
