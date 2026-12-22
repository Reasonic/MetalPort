"""Check one actual routed expert per DeepSeek-V3 or R1 MoE layer against CPU."""

import argparse
import json
import os
import sys
from pathlib import Path

import torch
from torch.nn import functional as F

import metalport
from benchmarks.frontier.fetch import deepseek
from metalport.rank_stream import resident

from .v3_ranges import Checkpoint, add_model, verify
from .v3_stream import Reader, name
from .v3_verify import describe, pair


@torch.inference_mode()
def check(args):
    ckpt = Checkpoint(
        args.cache, lock=json.loads(args.lock.read_text()), model=args.model
    )
    ranks = pair(args.run)
    summary, paths = describe(ckpt, ranks)
    verify(
        summary["torch"] == torch.__version__ and sorted(ckpt.lock) == paths,
        "Use the report and weight lock from this PyTorch build",
    )
    g = torch.Generator().manual_seed(7361)
    root = deepseek()
    sys.path.insert(0, str(root))
    rows = []
    with metalport.enable("mps", root=root, placement="dynamic") as ctx:
        import model

        verify(Path(model.__file__).resolve() == root / "model.py", "Unexpected source")
        with torch.device("meta"):
            block = model.Expert(7168, 2048).eval()
        for layer, ids, _ in ranks[0]["routes"][:58]:
            # The router may return an unsorted top-k. Use the first entry.
            expert = ids[0][0]
            group = (layer, expert)
            reader = Reader(ckpt, group, set())

            def read(key):
                return reader.read(key), reader.read(key + "_scale_inv")

            fields = {
                name(k).removeprefix(f"layers.{layer}.ffn.experts.{expert}."): k
                for k in ckpt.groups[group]
                if k.endswith(".weight")
            }
            x = torch.randn(4, 7168, generator=g).bfloat16()
            with resident(
                block, fields, read, rank=expert // 128, world=2, device="mps"
            ):
                y = block(x.to("mps")).cpu().float()
                ref = {}
                for matrix in ("gate", "up", "down"):
                    key = f"model.layers.{layer}.mlp.experts.{expert}.{matrix}_proj.weight"
                    packed, scale = read(key)
                    w = packed.float() * scale.repeat_interleave(
                        128, 0
                    ).repeat_interleave(128, 1)
                    actual = block.get_parameter(
                        name(key).split(f".experts.{expert}.")[1]
                    )
                    verify(
                        torch.equal(w.bfloat16(), actual.cpu()), "Incorrect BF16 matrix"
                    )
                    ref[matrix] = w
                h = F.silu(x.float() @ ref["gate"].T) * (x.float() @ ref["up"].T)
                expected = h @ ref["down"].T
                error = float((y - expected).norm() / expected.norm())
                verify(error < 0.02, "Expert relative error exceeds 2%")
                rows.append(dict(layer=layer, expert=expert, relative=error))
        verify(ctx.counts["e4m3.unpack/metal"] == 174, "Missing Metal decodes")
    return dict(
        torch=torch.__version__,
        revision=ckpt.revision,
        seed=7361,
        matrices=174,
        exact_bf16=True,
        rows=rows,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    add_model(p)
    for arg in ("cache", "run", "lock", "out"):
        p.add_argument(arg, type=Path)
    args = p.parse_args()
    verify(
        os.getenv("PYTORCH_ENABLE_MPS_FALLBACK", "0") == "0"
        and torch.backends.mps.is_available(),
        "MPS required",
    )
    torch.set_num_threads(2)
    data = check(args)
    args.out.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    print(data["torch"], len(data["rows"]), max(r["relative"] for r in data["rows"]))


if __name__ == "__main__":
    main()
