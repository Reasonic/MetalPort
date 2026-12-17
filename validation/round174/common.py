"""One isolated process per extension family and placement."""

from pathlib import Path
from contextlib import contextmanager
import torch
import json
import sys
import os
import time
import metalport
from metalport.compiler import use_compiler

root = Path(".cache/round174").resolve()
mode = sys.argv[1]
dest = Path(sys.argv[2])
dest.mkdir(exist_ok=True, parents=True)
assert os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] == "0"


@contextmanager
def setup(name):
    path = root / name
    sys.path.insert(0, str(path))
    with (
        use_compiler(),
        metalport.enable("mps", root=path, placement=mode) as state,
        torch.inference_mode(),
    ):
        yield state


def gpu(x):
    return x.detach().contiguous().to("mps")


def check(y, ref, atol=3e-5, rtol=3e-5):
    assert y.is_mps and ref.device.type == "cpu" and ref.numel()
    out = y.cpu()
    torch.testing.assert_close(out, ref.detach(), atol=atol, rtol=rtol)
    return float((out - ref.detach()).abs().max())


@contextmanager
def step(state, r, topic, suite, route="compiler/llvm_metal"):
    torch.manual_seed(1000 * r + 33)
    before = dict(state.counts)
    start = time.perf_counter()
    rows = []
    yield rows
    torch.mps.synchronize()
    counts = {
        k: v - before.get(k, 0) for k, v in state.counts.items() if v > before.get(k, 0)
    }
    assert counts.get(route, 0) and rows, counts
    result = dict(
        round=r,
        topic=topic,
        suite=suite,
        mode=mode,
        counts=counts,
        rows=rows,
        seconds=time.perf_counter() - start,
    )
    (dest / f"{r}-{mode}.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(r, mode, topic, counts[route], flush=True)
