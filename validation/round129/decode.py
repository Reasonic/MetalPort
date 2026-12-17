"""Alternate eight-step greedy decoding using exact weight storage and cache reuse."""

import argparse
import copy
from contextlib import nullcontext
import hashlib
from itertools import permutations
import json
import os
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


def check_story(model, tokenizer, linear, folder, baseline):
    """Exercise a second prompt with model prefill and longer greedy generation."""
    text = "".join(
        f"On day {i} the tide was {i % 7} metres high and the wind came from the {d}.\n"
        for i, d in enumerate(["north", "east", "south", "west"] * 10)
    )
    text += (
        "Write a story about a lighthouse keeper who discovers something unexpected.\n"
    )
    ids = torch.tensor([tokenizer.encode(text).ids], device="mps")
    assert 512 <= ids.shape[-1] < 1900
    results = {}
    for mode in (baseline, "packed"):
        with (
            use_compiler(reserve_kv=True) if baseline == "reserve" else nullcontext(),
            metalport.enable(
                "mps", root=folder, pack_linear=linear if mode == "packed" else False
            ) as state,
        ):
            tokens = ids
            prefix = None
            scores = []
            for _ in range(64):
                out = model(
                    input_ids=tokens,
                    past_key_values=prefix,
                    use_cache=True,
                    logits_to_keep=1,
                )
                prefix = out.past_key_values
                scores.append(out.logits[:, -1])
                tokens = scores[-1].argmax(-1, keepdim=True)
            calls = dict(state.counts)
        logits = torch.stack(scores).cpu()
        assert logits.isfinite().all()
        if mode == "packed":
            assert calls.get("linear/packed", 0) > 0
        results[mode] = dict(
            generated=logits.argmax(-1).flatten().tolist(),
            logits_sha256=hashlib.sha256(logits.numpy().tobytes()).hexdigest(),
            cache_sha256=cache_digest(prefix),
        )
    assert results[baseline] == results["packed"]
    return dict(
        prompt_tokens=ids.shape[-1], packed_calls=calls["linear/packed"], paths=results
    )


def cache_digest(prefix):
    h = hashlib.sha256()
    for layer in prefix.layers:
        for tensor in (layer.keys, layer.values):
            h.update(tensor.cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


@torch.inference_mode()
def run(name, length):
    folder = DATA / name
    for filename, item in LOCK[name]["files"].items():
        assert digest(folder / filename, item["hash"]) == item["digest"]
    tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
    prompt = "".join(f"Parcel {i} is on shelf {i % 79}.\n" for i in range(550))
    context = tokenizer.encode(prompt).ids[:length]
    assert len(context) == length
    ids = torch.tensor(
        [context + tokenizer.encode("Parcel", add_special_tokens=False).ids[:1]],
        device="mps",
    )
    options = dict(local_files_only=True, use_safetensors=True, dtype=torch.float32)
    native = (
        AutoModelForCausalLM.from_pretrained(
            folder, attn_implementation="sdpa", **options
        )
        .eval()
        .to("mps")
    )
    cache = native(
        input_ids=ids[:, :length], use_cache=True, logits_to_keep=1
    ).past_key_values
    linear = LinearCache()
    # Gemma uses sliding windows. Keep its native SDPA path and isolate weight packing.
    flash = name != "gemma"
    baseline = "reserve" if flash else "plain"
    with (
        use_compiler() if flash else nullcontext(),
        metalport.enable("mps", root=folder, pack_linear=linear),
    ):
        compiled = (
            AutoModelForCausalLM.from_pretrained(
                folder,
                attn_implementation="flash_attention_2" if flash else "sdpa",
                **options,
            )
            .eval()
            .cuda()
        )
    nets = {"native": native, baseline: compiled, "packed": compiled}
    times = {k: [] for k in nets}
    hashes = {}
    sync = torch.mps.synchronize
    gold = None
    counts = {}
    errors = {}
    caches = {}
    cold = {}
    for trial, order in enumerate(
        [tuple(nets), tuple(reversed(nets)), *permutations(nets)]
    ):
        for mode in order:
            model = nets[mode]
            prefix = copy.deepcopy(cache)
            token = ids[:, -1:]
            scores = []
            tokens = []
            active = mode != "native"
            with (
                use_compiler(reserve_kv=True) if active and flash else nullcontext(),
                (
                    metalport.enable(
                        "mps",
                        root=folder,
                        pack_linear=linear if mode == "packed" else False,
                    )
                    if active
                    else nullcontext()
                ) as state,
            ):
                sync()
                start = perf_counter()
                for step in range(8):
                    out = model(
                        input_ids=token,
                        past_key_values=prefix,
                        use_cache=True,
                        logits_to_keep=1,
                    )
                    prefix = out.past_key_values
                    scores.append(out.logits[:, -1])
                    token = scores[-1].argmax(-1, keepdim=True)
                    tokens.append(token)
                sync()
                elapsed = 1000 * (perf_counter() - start)
                if active:
                    counts[mode] = dict(state.counts)
                if active and flash:
                    assert (
                        counts[mode]["compiler/hf_attention"]
                        == 8 * model.config.num_hidden_layers
                    )
            logits = torch.stack(scores).float().cpu()
            assert logits.isfinite().all() and prefix.get_seq_length() == length + 8
            if gold is None:
                gold = logits
            assert torch.equal(logits.argmax(-1), gold.argmax(-1))
            err = float((logits - gold).norm() / gold.norm())
            assert err < 1e-4
            fingerprint = hashlib.sha256(logits.numpy().tobytes()).hexdigest()
            assert hashes.setdefault(mode, fingerprint) == fingerprint
            errors[mode] = max(err, errors.get(mode, 0))
            if trial in (0, 7):
                signature = cache_digest(prefix)
                assert caches.setdefault(mode, signature) == signature
            if active and flash:
                assert (
                    counts[mode]["compiler/kv_reserve"]
                    == model.config.num_hidden_layers
                )
                assert (
                    counts[mode]["compiler/kv_reuse"]
                    == 7 * model.config.num_hidden_layers
                ), counts
            if mode != "native" and "packed" in hashes and baseline in hashes:
                assert hashes["packed"] == hashes[baseline]
            print(trial, mode, round(elapsed, 2), fingerprint[:8], flush=True)
            if trial == 0:
                cold[mode] = dict(ms=elapsed, counts=counts.get(mode, {}))
            if mode == "packed":
                assert counts[mode].get("linear/packed", 0) > 0, counts
                assert not counts[mode].get("linear/reduction_mismatch", 0)
            if trial >= 2:
                times[mode].append(elapsed)
    ms = {k: median(t) for k, t in times.items()}
    assert caches["packed"] == caches[baseline]
    print(ms, flush=True)
    return dict(
        software=runtime_info(torch),
        chip=torch.backends.mps.get_name(),
        transformers=transformers.__version__,
        checkpoint=LOCK[name]["files"]["model.safetensors"]["digest"],
        context=length,
        dtype="float32",
        generated=torch.cat(tokens, 1)[0].tolist(),
        logits_sha256=hashes,
        counts=counts,
        model=name,
        cache_sha256=caches,
        max_relative_l2=errors,
        median_ms=ms,
        samples_ms=times,
        first_trial=cold,
        extra_bytes=linear.nbytes,
        story=check_story(compiled, tokenizer, linear, folder, baseline),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sizes = {"qwen": 4096, "llama": 1536, "qwen3": 2048, "gemma": 1024}
    parser.add_argument("model", choices=sizes)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    assert (
        __debug__
        and not args.out.exists()
        and os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] == "0"
    )
    torch.set_num_threads(1)
    result = run(args.model, sizes[args.model])
    with args.out.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
