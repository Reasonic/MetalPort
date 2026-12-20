"""Validate event ordering through two queues with real gated MLP weights."""

import argparse
import hashlib
import os
from pathlib import Path
from unittest.mock import patch

from safetensors import safe_open
import torch
from torch.nn import functional as F

import metalport
from metalport.benchmark import runtime_info
from metalport.graph import capture_with_backend
from metalport.queue_bridge import _REVISION
from metalport.streams import NativeQueue
from .cache_decode import LOCK
from .bf16_replay import sha, write


def join(gate, up, down, residual):
    return F.linear(F.silu(gate) * up, down) + residual


def run(session, streams, weights, batch, length, seed):
    a, b = streams
    primary = session.default_queue()
    gate, up, down = weights
    dtype = gate.dtype
    width = gate.shape[1]
    inputs = torch.randn(
        (32, batch, length, width),
        generator=torch.Generator().manual_seed(seed),
        dtype=dtype,
    ).to("mps")
    x = torch.zeros_like(inputs[0])
    one, g = capture_with_backend("aten", F.linear, x, gate)
    two, u = capture_with_backend("aten", F.linear, x, up)
    three, y = capture_with_backend("aten", join, g, u, down, x)
    addresses = [t.data_ptr() for t in (x, g, u, y)]
    expected = torch.stack(
        [join(F.linear(z, gate), F.linear(z, up), down, z) for z in inputs]
    )
    assert expected.isfinite().all()
    values = []
    # Forbid both explicit host wait paths throughout submission. This does
    # not measure overlap or rule out implicit synchronization in PyTorch.
    with (
        patch.object(
            torch.mps, "synchronize", side_effect=AssertionError("global fence")
        ),
        patch.object(
            NativeQueue, "synchronize", side_effect=AssertionError("queue fence")
        ),
    ):
        for i, z in enumerate(inputs):
            x.copy_(z)
            ready = primary.record_event()
            ga = one.replay_async(a, wait_for=(ready,))
            ub = two.replay_async(b, wait_for=(ready,))
            joined = three.replay_async(b if i % 4 < 2 else a, wait_for=(ga, ub))
            primary.wait_event(joined)
            values.append(y.clone())
            a, b = b, a
    primary.synchronize()
    actual = torch.stack(values)
    assert [t.data_ptr() for t in (x, g, u, y)] == addresses
    assert torch.equal(expected, actual)
    for graph in (one, two, three):
        graph.reset()
    return dict(
        dtype=str(dtype).split(".")[-1],
        batch=batch,
        tokens=length,
        seed=seed,
        submissions=len(values),
        elements=actual.numel(),
        input_sha256=sha(inputs),
        actual_sha256=sha(actual),
        reference_sha256=sha(expected),
        stable=True,
    )


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    if (
        not __debug__
        or os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") != "0"
        or torch.version.git_version != _REVISION
        or a.output.exists()
    ):
        p.error(
            "Use the verified native queue build with assertions, no fallback and a fresh output"
        )
    torch.set_num_threads(1)
    rows = []
    with metalport.enable("mps", native_streams=True) as session:
        streams = (session.new_stream(), session.new_stream())
        for i, name in enumerate(("q3", "q2", "coder", "smol", "small", "swallow")):
            spec = LOCK[name]
            path = a.root / name / "model.safetensors"
            with path.open("rb") as source:
                assert (
                    hashlib.file_digest(source, "sha256").hexdigest()
                    == spec["weights_sha256"]
                )
            with safe_open(path, framework="pt") as tensors:
                matrices = [
                    tensors.get_tensor(f"model.layers.0.mlp.{k}_proj.weight")
                    for k in ("gate", "up", "down")
                ]
            checks = []
            for dtype in (torch.float32, torch.bfloat16):
                weights = [x.to(device="mps", dtype=dtype) for x in matrices]
                for batch, length in ((1, 1), (2, 17)):
                    checks.append(
                        run(session, streams, weights, batch, length, 6711 + i)
                    )
                    print(
                        name, dtype, batch, length, checks[-1]["elements"], flush=True
                    )
            rows.append(
                dict(name=name, weights_sha256=spec["weights_sha256"], checks=checks)
            )
    write(
        a.output,
        dict(
            software=runtime_info(torch),
            torch_revision=_REVISION,
            implicit_fallback=False,
            rows=rows,
        ),
    )


if __name__ == "__main__":
    main()
