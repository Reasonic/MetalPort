"""Compare every FP32 logit of native MPS and MetalPort packed decoding."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

import torch
import transformers
import metalport
from fetch_ports import DATA, LOCK, digest
from metalport.benchmark import runtime_info
from metalport.linear_cache import LinearCache
from .graph_generate import PROMPTS, decode


def compare(name, tokens, prompts):
    folder = DATA / name
    meta = LOCK[name]["files"]["model.safetensors"]
    path = folder / "model.safetensors"
    assert digest(path, meta["hash"]) == meta["digest"]
    software = runtime_info(torch)
    local = dict(local_files_only=True, trust_remote_code=False)
    tokenizer = transformers.AutoTokenizer.from_pretrained(folder, **local)
    model = (
        transformers.AutoModelForCausalLM.from_pretrained(
            folder,
            attn_implementation="sdpa",
            dtype=torch.float32,
            use_safetensors=True,
            **local,
        )
        .eval()
        .to("mps")
    )
    cache = LinearCache()
    rows = []
    with torch.no_grad():
        for index, text in enumerate(PROMPTS[:prompts]):
            ids = tokenizer(text, return_tensors="pt").input_ids.to("mps")
            with torch.inference_mode():
                gold, expected = decode(model, ids, tokens)
            with metalport.enable("mps", root=folder, pack_linear=cache) as state:
                actual, logits = decode(model, ids, tokens)
            hits = state.counts["linear/packed"]
            assert hits > 0, state.counts
            assert gold == actual
            assert torch.equal(expected.view(torch.int32), logits.view(torch.int32)), (
                index,
                (expected - logits).abs().max(),
            )
            rows.append(
                dict(
                    prompt=index,
                    prompt_tokens=ids.shape[-1],
                    tokens=len(actual),
                    packed=hits,
                    logit_count=logits.numel(),
                    sha256=sha256(logits.numpy().tobytes()).hexdigest(),
                )
            )
            print(name, index, hits, flush=True)
    assert software == runtime_info(torch)
    assert digest(path, meta["hash"]) == meta["digest"]
    return dict(
        model=name,
        software=software,
        transformers=transformers.__version__,
        weights=meta,
        implicit_fallback=False,
        bit_exact=True,
        rows=rows,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("gemma", "qwen", "qwen3"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--prompts", type=int, default=len(PROMPTS))
    parser.add_argument("--tokens", type=int, default=128)
    args = parser.parse_args()
    if (
        not __debug__
        or not 1 <= args.prompts <= len(PROMPTS)
        or not 4 <= args.tokens <= 512
        or os.getenv("PYTORCH_ENABLE_MPS_FALLBACK") != "0"
    ):
        parser.error("Check prompt count, token count, assertions and MPS fallback")
    torch.set_num_threads(1)
    report = compare(args.model, args.tokens, args.prompts)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
