"""Exercise the primary 78 residue guards in unrolled and tail iterations."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import torch

import metalport
from metalport.compiler import sass, use_compiler

from .return_panel import monitor, signature
from .sm89_continuations import layout, offsets, run
from .verify_return_panel import ROOT


def cases():
    rng = torch.Generator().manual_seed(7841)
    for b, s, n, d, blocks in [
        (3, 17, 2, 4, 1),
        (2, 63, 12, 64, 31),
        (3, 127, 8, 128, 64),
        (2, 512, 16, 64, 128),
        (2, 1024, 32, 128, 256),
    ]:
        x = torch.randn(b, s, n, d, generator=rng)
        lengths = torch.tensor([0, s] + ([s // 2] if b == 3 else []), dtype=torch.int32)
        ref = x.transpose(1, 2).contiguous()
        ref[lengths == 0] = 0
        yield (
            [x, torch.full_like(ref, -42), lengths, s, n, d, x.numel()],
            {1: ref},
            (blocks,),
            (64,),
        )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    assert (
        os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] == "0"
        and torch.backends.mps.is_available()
    )
    torch.set_num_threads(1)
    row = next(
        r
        for r in json.loads((ROOT / "panel-2.14.0.json").read_bytes())["rows"]
        if (r["panel"], r["id"]) == ("primary", 78)
    )
    path = Path(".cache/binary/primary/78.cubin")
    raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == row["sha256"]
    ir = sass.translate(raw)
    positions = layout(ir)
    assert list(positions) == offsets(raw)
    pcs = [g["continuation"] for g in row["guards"]]
    trials = list(cases())
    assert all(t[2][0] <= min(pcs) for t in trials)
    with use_compiler(), metalport.enable("mps") as state:
        errors = run(path, state, trials)
        assert not any(errors), errors
        hits = run(path, state, trials, monitor(ir, positions, pcs), probe=True)
        assert not any(hits), hits
    data = dict(
        torch=torch.__version__,
        implicit_fallback=False,
        sha256=row["sha256"],
        seed=7841,
        guards=pcs,
        launches=list(map(signature, trials)),
        errors=errors,
        hit=hits,
    )
    args.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    print(torch.__version__, errors, hits)


if __name__ == "__main__":
    main()
