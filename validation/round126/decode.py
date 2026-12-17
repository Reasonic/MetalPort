"""Alternate eight-step greedy decoding from the same pretrained Qwen2.5 cache."""

import argparse
import copy
from contextlib import nullcontext
import hashlib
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
from fetch_ports import DATA, LOCK, digest


@torch.inference_mode()
def run():
    folder = DATA / "qwen"
    for filename, item in LOCK["qwen"]["files"].items():
        assert digest(folder / filename, item["hash"]) == item["digest"]
    tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
    prompt = "".join(f"Parcel {i} is on shelf {i % 79}.\n" for i in range(550))
    context = tokenizer.encode(prompt).ids[:4096]
    assert len(context) == 4096
    ids = torch.tensor([context + tokenizer.encode("Parcel").ids[:1]], device="mps")
    options = dict(local_files_only=True, use_safetensors=True, dtype=torch.float32)
    native = (
        AutoModelForCausalLM.from_pretrained(
            folder, attn_implementation="sdpa", **options
        )
        .eval()
        .to("mps")
    )
    cache = native(
        input_ids=ids[:, :4096], use_cache=True, logits_to_keep=1
    ).past_key_values
    with use_compiler(), metalport.enable("mps", root=folder):
        compiled = (
            AutoModelForCausalLM.from_pretrained(
                folder, attn_implementation="flash_attention_2", **options
            )
            .eval()
            .cuda()
        )
    nets = {"native": native, "metalport": compiled}
    times = {k: [] for k in nets}
    hashes = {}
    sync = torch.mps.synchronize
    gold = None
    for trial in range(10):
        for mode in list(nets)[:: (-1 if trial % 2 else 1)]:
            model = nets[mode]
            prefix = copy.deepcopy(cache)
            token = ids[:, -1:]
            scores = []
            tokens = []
            active = mode == "metalport"
            with (
                use_compiler() if active else nullcontext(),
                (
                    metalport.enable("mps", root=folder) if active else nullcontext()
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
                    counts = dict(state.counts)
                    assert (
                        counts["compiler/hf_attention"]
                        == 8 * model.config.num_hidden_layers
                    )
            logits = torch.stack(scores).float().cpu()
            assert logits.isfinite().all() and prefix.get_seq_length() == 4104
            if gold is None:
                gold = logits
            assert torch.equal(logits.argmax(-1), gold.argmax(-1))
            err = float((logits - gold).norm() / gold.norm())
            assert err < 1e-4
            fingerprint = hashlib.sha256(logits.numpy().tobytes()).hexdigest()
            assert hashes.setdefault(mode, fingerprint) == fingerprint
            if trial >= 2:
                times[mode].append(elapsed)
    ms = {k: median(t) for k, t in times.items()}
    print(ms, counts, flush=True)
    return dict(
        software=runtime_info(torch),
        chip=torch.backends.mps.get_name(),
        transformers=transformers.__version__,
        checkpoint=LOCK["qwen"]["files"]["model.safetensors"]["digest"],
        context=4096,
        dtype="float32",
        generated=torch.cat(tokens, 1)[0].tolist(),
        logits_sha256=hashes,
        counts=counts,
        median_ms=ms,
        samples_ms=times,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    assert (
        __debug__
        and not args.out.exists()
        and os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] == "0"
    )
    torch.set_num_threads(1)
    result = run()
    with args.out.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
