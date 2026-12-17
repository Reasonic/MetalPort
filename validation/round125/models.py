"""Paired pretrained model checks using local safetensors, fixed prompts and FP32."""

import argparse
import gc
import json
import os
from pathlib import Path
from statistics import median
import time

import torch
import transformers
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

import metalport
from fetch_ports import LOCK, DATA, digest
from metalport.compiler import use_compiler

PROMPTS = (
    "Autumn leaves fell on the water.",
    "The blue whale is the largest animal on Earth. Its heart is about the size of",
    "The rain had stopped by the time the doors opened. We stepped outside and listened to the last drops falling from the trees.",
)


def prepare(name):
    folder = DATA / name
    for filename, item in LOCK[name]["files"].items():
        assert digest(folder / filename, item["hash"]) == item["digest"]
    tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
    return folder, [tokenizer.encode(p, add_special_tokens=False).ids for p in PROMPTS]


def model(folder, backend):
    return AutoModelForCausalLM.from_pretrained(
        folder,
        local_files_only=True,
        use_safetensors=True,
        dtype=torch.float16 if backend == "flash_attention_2" else torch.float32,
        attn_implementation=backend,
    ).eval()


def batch(ids, side):
    n = max(map(len, ids))
    x = torch.zeros(len(ids), n, dtype=torch.long)
    mask = torch.zeros_like(x)
    for i, row in enumerate(ids):
        start = 0 if side == "right" else n - len(row)
        x[i, start : start + len(row)] = torch.tensor(row)
        mask[i, start : start + len(row)] = 1
    return x, mask


def forward(net, data, decode):
    ids, mask = data
    pos = (mask.cumsum(-1) - 1).clamp_min(0)
    result = net(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=decode)
    scores = [result.logits]
    for _ in range(4 if decode else 0):
        mask = torch.cat((mask, torch.ones_like(mask[:, :1])), dim=1)
        result = net(
            input_ids=result.logits[:, -1].argmax(-1, keepdim=True),
            attention_mask=mask,
            position_ids=mask.sum(-1, keepdim=True) - 1,
            past_key_values=result.past_key_values,
            use_cache=True,
        )
        scores.append(result.logits)
    return scores


def live(outputs, mask):
    values = [t.cpu() for t in outputs]
    assert all(x.isfinite().all() and x.dtype == torch.float32 for x in values)
    return torch.cat([values[0][mask.bool()]] + [v[:, 0] for v in values[1:]])


def check(actual, gold):
    assert actual.shape == gold.shape
    error = float((actual - gold).norm() / gold.norm())
    matches = int((actual.argmax(-1) == gold.argmax(-1)).sum())
    assert error < 0.001 and matches == len(gold), (error, matches, len(gold))
    return dict(relative_l2=error, top1=matches, total=len(gold))


@torch.inference_mode()
def run(name, reverse):
    folder, ids = prepare(name)
    cases = {
        "left": batch(ids, "left"),
        "right": batch(ids, "right"),
        "single": batch(ids[2:], "left"),
    }
    cpu = model(folder, "eager")
    gold = {side: live(forward(cpu, data, side == "left"), data[1]) for side, data in cases.items()}
    del cpu
    gc.collect()
    rows = {}
    order = ("native", "metalport")
    for backend in reversed(order) if reverse else order:
        from contextlib import ExitStack

        with ExitStack() as stack:
            if backend == "metalport":
                stack.enter_context(use_compiler(transformers_fp32=True))
                state = stack.enter_context(metalport.enable("mps", root=folder))
                net = model(folder, "flash_attention_2").cuda()
            else:
                net = model(folder, "sdpa").to("mps")
            assert net.dtype == torch.float32 and all(t.is_mps for t in net.parameters())
            for side, data in cases.items():
                tensors = tuple(t.cuda() if backend == "metalport" else t.to("mps") for t in data)
                decode = side == "left"
                raw = forward(net, tensors, decode)
                metrics = check(live(raw, data[1]), gold[side])
                samples = []
                for step in range(8):
                    torch.mps.synchronize()
                    t = time.perf_counter()
                    raw = forward(net, tensors, decode)
                    torch.mps.synchronize()
                    elapsed = (time.perf_counter() - t) * 1000
                    if step:
                        samples.append(elapsed)
                check(live(raw, data[1]), gold[side])
                rows.setdefault(side, {})[backend] = dict(
                    **metrics, median_ms=median(samples), times_ms=samples
                )
                print(name, side, backend, metrics, round(median(samples), 2), flush=True)
            if backend == "metalport":
                counts = dict(state.counts)
                layers = net.config.num_hidden_layers
                assert counts["compiler/hf_padding"] == layers * 6 * 9, counts
                assert counts["compiler/hf_attention"] == layers * 7 * 9
                assert counts["compiler/hf_promote_fp32"] == 1
            del net, raw
        gc.collect()
        torch.mps.empty_cache()
    return dict(
        name=name,
        checkpoint=LOCK[name]["files"]["model.safetensors"]["digest"],
        counts=counts,
        lengths=list(map(len, ids)),
        rows=rows,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--reverse", action="store_true", help="Time MetalPort first")
    args = parser.parse_args()
    assert __debug__ and not args.out.exists() and os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] == "0"
    torch.set_num_threads(4)
    result = dict(
        torch=torch.__version__,
        transformers=transformers.__version__,
        chip=torch.backends.mps.get_name(),
        models=[run(name, args.reverse) for name in ("gpt2", "qwen3")],
    )
    with args.out.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
