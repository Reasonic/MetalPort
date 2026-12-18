"""Capture every decoder layer, attention, cache writes and LM head in one executable."""

import argparse
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import time

import torch
import transformers as tr

from metalport.benchmark import runtime_info
from metalport.graph import capture_with_backend
from metalport.runtime import Unsupported
from metalport.sdpa_layout import fp32_sdpa
from .graph_generate import PROMPTS, LIMITS


def buffers(cache):
    return [t for layer in cache.layers for t in (layer.keys, layer.values)]


def norm_error(y, ref):
    a, b = y.float(), ref.float()
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    return float((a - b).norm() / b.norm().clamp_min(1.0e-12))


def run(model, prompts, count, size, dtype, backend="mpsgraph"):
    ids = torch.zeros((1, 1), device="mps", dtype=torch.long)
    pos = torch.zeros_like(ids)
    ix = torch.zeros(1, device="mps", dtype=torch.long)
    mask = torch.zeros((1, 1, 1, size), device="mps", dtype=dtype)
    current, control = [
        tr.StaticCache(config=model.config, max_cache_len=size) for _ in range(2)
    ]
    modern = int(tr.__version__.split(".")[0]) >= 5

    def forward(cache, tokens, position, index, bias):
        args = (
            dict(cache=cache)
            if modern
            else dict(past_key_values=cache, cache_position=index)
        )
        return model(
            input_ids=tokens,
            position_ids=position,
            attention_mask=bias,
            use_cache=True,
            **args,
        ).logits

    def decode(cache):
        return forward(cache, ids, pos, ix, mask)

    g = None
    rows = []
    for p, tokens in enumerate(prompts):
        length = tokens.numel() - 1
        assert 0 < length <= size - count
        start = torch.arange(length, device="mps")
        attn = torch.zeros(1, 1, length, size, device="mps", dtype=dtype)
        attn.masked_fill_(
            torch.ones(length, size, dtype=torch.bool, device="mps").triu(1), -torch.inf
        )
        for cache in (current, control):
            if g is not None:
                cache.reset()
            forward(cache, tokens[:, :-1], start[None], start, attn)
        ids.copy_(tokens[:, -1:])
        pos.fill_(length)
        ix.fill_(length)
        if g is None:
            initial = [t.clone() for t in buffers(current)]
            g, logits = capture_with_backend(backend, decode, current)
            ptrs = [
                t.data_ptr() for t in (*buffers(current), ids, pos, ix, mask, logits)
            ]
            assert all(torch.equal(a, b) for a, b in zip(initial, buffers(current)))
        expected, actual = [], []
        identical = True
        worst = 0.0
        times = [0.0, 0.0]
        for j in range(count):
            offset = length + j
            pos.fill_(offset)
            ix.fill_(offset)
            mask.fill_(-torch.inf)
            mask[..., : offset + 1].zero_()
            torch.mps.synchronize()
            start_time = time.perf_counter()
            target = decode(control)
            torch.mps.synchronize()
            times[0] += time.perf_counter() - start_time
            start_time = time.perf_counter()
            g.replay()
            torch.mps.synchronize()
            times[1] += time.perf_counter() - start_time
            assert ptrs == [
                t.data_ptr() for t in (*buffers(current), ids, pos, ix, mask, logits)
            ]
            y, ref = logits.cpu(), target.cpu()
            if not (torch.isfinite(y).all() and torch.isfinite(ref).all()):
                rows.append(
                    dict(
                        prompt=p,
                        prefill=length,
                        failed_step=j,
                        passed=False,
                        replay_nonfinite=int((~torch.isfinite(y)).sum()),
                        eager_nonfinite=int((~torch.isfinite(ref)).sum()),
                    )
                )
                break
            identical = identical and torch.equal(y, ref)
            worst = max(worst, norm_error(y, ref))
            expected.append(int(ref.argmax()))
            actual.append(int(y.argmax()))
            # Keep the input context identical even after a differing prediction.
            ids.fill_(expected[-1])
        if len(actual) != count:
            print(rows[-1], flush=True)
            continue
        base = buffers(control)
        out = buffers(current)
        for a, b in zip(out, base):
            assert torch.equal(a[:, :, :length], b[:, :, :length])
            assert torch.equal(a[:, :, length + count :], b[:, :, length + count :])
        error = norm_error(torch.stack(out).cpu(), torch.stack(base).cpu())
        limit = LIMITS[dtype]
        item = dict(
            prompt=p,
            prefill=length,
            expected=expected,
            actual=actual,
            matches=sum(a == b for a, b in zip(expected, actual)),
            logits_equal=identical,
            cache_equal=all(torch.equal(a, b) for a, b in zip(out, base)),
            logit_error=worst,
            kv_error=error,
            eager_s=times[0],
            replay_s=times[1],
            passed=actual == expected and max(error, worst) <= limit,
        )
        if backend == "aten":
            item["passed"] &= item["logits_equal"] and item["cache_equal"]
        rows.append(item)
        print(p, item["matches"], worst, error, item["passed"], flush=True)
    # Reject an invalid token before it can change any bound state.
    before = [t.clone() for t in buffers(current)]
    ids.fill_(model.config.vocab_size)
    try:
        g.replay()
    except Unsupported as exc:
        assert "index out of bounds" in str(exc)
    else:
        raise AssertionError("Invalid token accepted")
    assert all(torch.equal(a, b) for a, b in zip(before, buffers(current)))
    result = dict(
        nodes=len(g._capture.nodes),
        layers=len(current.layers),
        cache_buffers=len(before),
        stable_addresses=True,
        rejected_token=True,
        dtype=str(dtype),
        limit=limit,
        capacity=size,
        tokens=count,
        trials=rows,
    )
    g.reset()
    return result


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("--tokens", type=int, default=32)
    p.add_argument("--size", type=int, default=128)
    p.add_argument("--prompts", type=int, default=4)
    p.add_argument(
        "--dtype", choices=["float32", "bfloat16", "float16"], default="float32"
    )
    p.add_argument("--backend", choices=("aten", "mpsgraph"), default="mpsgraph")
    p.add_argument(
        "--fp32-sdpa",
        action="store_true",
        help="Widen only MPS attention on both sides",
    )
    a = p.parse_args()
    assert __debug__ and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "0"
    assert 0 < a.tokens < a.size <= 4096 and 0 < a.prompts <= len(PROMPTS)
    torch.set_num_threads(1)
    dtype = getattr(torch, a.dtype)
    local = dict(local_files_only=True, trust_remote_code=False)
    tok = tr.AutoTokenizer.from_pretrained(a.model, **local)
    m = (
        tr.AutoModelForCausalLM.from_pretrained(
            a.model,
            dtype=dtype,
            attn_implementation="sdpa",
            use_safetensors=True,
            **local,
        )
        .eval()
        .to("mps")
    )
    prompts = [
        tok(s, return_tensors="pt").input_ids.to("mps") for s in PROMPTS[: a.prompts]
    ]
    with fp32_sdpa() if a.fp32_sdpa else nullcontext():
        report = run(m, prompts, a.tokens, a.size, dtype, a.backend)
    report["fp32_sdpa"] = a.fp32_sdpa
    with (a.model / "model.safetensors").open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    report.update(
        backend=a.backend,
        software=runtime_info(torch),
        transformers=tr.__version__,
        weights_sha256=digest,
        model=m.config.model_type,
    )
    a.dest.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if not all(r["passed"] for r in report["trials"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
