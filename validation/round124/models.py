"""Alternate complete cached decode trials on pinned pretrained models."""

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import torch
import transformers
from transformers import AutoModelForCausalLM

import metalport
from metalport import infer_paged

ROOT = Path(__file__).resolve().parents[2]


def checkpoint(name):
    if name == "qwen":
        folder = ROOT / ".cache/ports/qwen"
        digest = json.loads((ROOT / "ports.lock.json").read_bytes())["qwen"]["files"][
            "model.safetensors"
        ]["digest"]
    else:
        folder = ROOT / ".cache/transfer1/project/smollm"
        digest = json.loads((ROOT / "benchmarks/transfer/extra.json").read_bytes())["files"][
            "smollm/model.safetensors"
        ]["sha256"]
    with (folder / "model.safetensors").open("rb") as file:
        assert hashlib.file_digest(file, "sha256").hexdigest() == digest
    return folder, digest


@torch.inference_mode()
def run(name, n, dtype):
    folder, digest = checkpoint(name)
    net = (
        AutoModelForCausalLM.from_pretrained(
            folder,
            local_files_only=True,
            use_safetensors=True,
            dtype=dtype,
            attn_implementation="sdpa",
        )
        .eval()
        .to("mps")
    )
    ids = torch.randint(
        0, net.config.vocab_size, (1, n + 1), generator=torch.Generator().manual_seed(124)
    ).to("mps")
    cache = net(input_ids=ids[:, :n], use_cache=True, logits_to_keep=1).past_key_values
    schedule = ("independent", "shared")
    times = {k: [] for k in schedule}
    hashes = set()
    original = infer_paged._head_tile
    sync = torch.mps.synchronize
    for trial in range(10):
        for mode in schedule[:: 1 if trial % 2 == 0 else -1]:
            prefix = copy.deepcopy(cache)
            token = ids[:, -1:]
            with (
                patch.object(
                    infer_paged, "_head_tile", original if mode == "shared" else lambda *_: None
                ),
                metalport.enable(
                    "mps", root=Path(__file__).parent, placement="source", external_sdpa=True
                ) as session,
            ):
                scores = []
                tokens = []
                sync()
                t = perf_counter()
                for step in range(8):
                    out = net(
                        input_ids=token, past_key_values=prefix, use_cache=True, logits_to_keep=1
                    )
                    prefix = out.past_key_values
                    scores.append(out.logits[:, -1])
                    token = scores[-1].argmax(-1, keepdim=True)
                    tokens.append(token)
                sync()
                elapsed = 1000 * (perf_counter() - t)
                calls = session.counts.get("attention/shared_kv_heads", 0)
                assert calls == (net.config.num_hidden_layers * 8 if mode == "shared" else 0), (
                    session.counts
                )
                assert (
                    session.counts.get("attention/dense_gqa_metal")
                    == net.config.num_hidden_layers * 8
                )
            logits = torch.stack(scores).cpu()
            assert logits.isfinite().all() and prefix.get_seq_length() == n + 8
            result = hashlib.sha256(logits.contiguous().view(torch.uint8).numpy().tobytes())
            for layer in prefix.layers:
                for kv in (layer.keys, layer.values):
                    data = kv[:, :, n:].cpu().contiguous()
                    assert data.isfinite().all()
                    result.update(data.view(torch.uint8).numpy().tobytes())
            hashes.add(result.hexdigest())
            assert len(hashes) == 1, (name, mode, trial, "changed predictions or cache")
            if trial >= 2:
                times[mode].append(elapsed)
    med = {k: median(v) for k, v in times.items()}
    row = dict(
        model=name,
        weight_sha256=digest,
        context=n,
        dtype=str(dtype),
        tokens=torch.cat(tokens, 1)[0].tolist(),
        logits_and_kv_sha256=hashes.pop(),
        samples_ms=times,
        median_ms=med,
        ratio=med["independent"] / med["shared"],
    )
    print(name, n, dtype, med, row["ratio"], flush=True)
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    assert (
        __debug__
        and torch.backends.mps.is_available()
        and os.getenv("PYTORCH_ENABLE_MPS_FALLBACK") == "0"
    )
    torch.set_num_threads(1)
    cases = [
        ("smollm", 1536, torch.float16),
        ("qwen", 4096, torch.float16),
        ("qwen", 4096, torch.bfloat16),
        ("qwen", 8192, torch.float16),
    ]
    data = dict(
        chip=torch.backends.mps.get_name(),
        torch=torch.__version__,
        transformers=transformers.__version__,
        seed=124,
        rows=[run(*case) for case in cases],
    )
    with args.output.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")
