"""Compare pretrained prefill across unmodified Transformers implementations."""

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
from statistics import median
import time
import os
import torch
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM
import metalport
from metalport.benchmark import runtime_info
from fetch_ports import LOCK, DATA, digest


@torch.inference_mode()
def run(name):
    folder = DATA / name
    for file, entry in LOCK[name]["files"].items():
        assert digest(folder / file, entry["hash"]) == entry["digest"]
    tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
    text = "".join(
        f"On day {i} our train reached a little village in the mountains. "
        for i in range(140)
    )
    tokens = tok.encode(text).ids[:1024]
    assert len(tokens) == 1024
    model = (
        AutoModelForCausalLM.from_pretrained(
            folder,
            local_files_only=True,
            use_safetensors=True,
            attn_implementation="sdpa",
            dtype=torch.float32,
        )
        .eval()
        .to("mps")
    )
    x = torch.tensor([tokens], device="mps")
    gold = None
    results = {}
    for i in range(6):
        for mode in ("native", "off", "auto")[:: (-1 if i % 2 else 1)]:
            os.environ["METALPORT_TILED_ATTENTION"] = "0" if mode == "off" else "auto"
            with (
                nullcontext()
                if mode == "native"
                else metalport.enable("mps", root=folder)
            ) as state:
                torch.mps.synchronize()
                start = time.perf_counter()
                logits = model(input_ids=x, use_cache=False, logits_to_keep=8).logits
                torch.mps.synchronize()
                elapsed = 1000 * (time.perf_counter() - start)
                counts = dict(state.counts) if state else {}
            scores = logits.cpu()
            if gold is None:
                gold = scores
            rel = float((scores - gold).norm() / gold.norm())
            hits = int((scores.argmax(-1) == gold.argmax(-1)).sum())
            print(
                name,
                mode,
                round(elapsed, 2),
                rel,
                hits,
                counts.get("attention/tiled", 0),
                flush=True,
            )
            assert hits == 8 and rel < 1e-4
            row = results.setdefault(
                mode,
                dict(
                    times_ms=[],
                    tiled=counts.get("attention/tiled", 0),
                    relative_l2=rel,
                    matches=hits,
                ),
            )
            row["relative_l2"] = max(rel, row["relative_l2"])
            assert row["tiled"] == counts.get("attention/tiled", 0)
            if i:
                row["times_ms"].append(elapsed)
    for r in results.values():
        r["median_ms"] = median(r["times_ms"])
    return dict(
        name=name,
        checkpoint=LOCK[name]["files"]["model.safetensors"]["digest"],
        rows=results,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("models", nargs="+")
    args = parser.parse_args()
    assert (
        __debug__
        and not args.out.exists()
        and os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] == "0"
    )
    torch.set_num_threads(1)
    rows = []
    for name in args.models:
        rows.append(run(name))
        torch.mps.empty_cache()
    args.out.write_text(
        json.dumps(
            dict(
                software=runtime_info(torch),
                chip=torch.backends.mps.get_name(),
                tokens=1024,
                dtype="float32",
                rows=rows,
            ),
            indent=2,
        )
        + "\n"
    )
