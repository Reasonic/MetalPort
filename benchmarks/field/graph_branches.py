"""Replay native conditional graphs on pinned pretrained layer pairs."""

import argparse
import json
import os
from pathlib import Path
from unittest.mock import patch

import torch

from metalport.graph import capture, graph_pool_handle
from metalport.graph_control import capture_choice, capture_control

from . import visible


class Route(torch.nn.Module):
    """The router is a test harness. Both arms are original checkpoint layers."""

    def __init__(self, left, right):
        super().__init__()
        self.left = left
        self.right = right

    def forward(self, predicate, x):
        return torch.cond(
            predicate, lambda z: self.left(z), lambda z: self.right(z), (x,)
        )


def check(name, root, pool):
    wrapped, batches, _ = visible.backbone(name, root)
    model = wrapped.model
    if name == "distil":
        left, right = (layer.ffn for layer in model.transformer.layer[:2])
    elif name == "regs":
        left, right = (layer.mlp for layer in model.encoder.layer[:2])
    elif name == "bart":
        left, right = (layer.fc1 for layer in model.encoder.layers[:2])
    else:
        left, right = (layer.intermediate for layer in model.encoder.layer[:2])
    ids, mask = batches[0]
    if name == "bart":
        # The second input in this fixture holds decoder IDs.
        mask = torch.ones_like(ids)
    encoder = model.encoder if name == "bart" else model
    samples = []
    for i in range(4):
        if name == "regs":
            encoded = model(pixel_values=ids.roll(i, -1))
        else:
            encoded = encoder(input_ids=ids.roll(i, 1), attention_mask=mask)
        samples.append(encoded.last_hidden_state.flatten(0, 1).contiguous())
    gate = Route(left, right).eval()
    x = samples[0].clone()
    flag = torch.tensor(True, device="mps")
    refs = [(left(v), right(v)) for v in samples]
    # Dynamo 2.14 cannot inline the two DistilBERT signature inspections.
    split = name == "distil"
    if split:
        g, out = capture_choice(flag, left, right, (x,), pool=pool)
    else:
        g, out = capture_control(gate, (flag, x), pool=pool)
    plain = [capture(m, x) for m in (left, right)]
    addr = out.data_ptr()
    errors = []
    routing_errors = []
    with (
        patch.object(gate, "forward", side_effect=AssertionError("router reentry")),
        patch.object(left, "forward", side_effect=AssertionError("left reentry")),
        patch.object(right, "forward", side_effect=AssertionError("right reentry")),
    ):
        for k in range(16):
            i, arm = k % 4, (k // 4 + k) % 2
            x.copy_(samples[i])
            flag.fill_(arm == 0)
            g.replay()
            assert out.data_ptr() == addr and g.pool() is pool
            straight, original = plain[arm]
            straight.replay()
            routing_errors.append(float((out - original).abs().max()))
            assert torch.equal(out.view(torch.int32), original.view(torch.int32))
            ref = refs[i][arm]
            torch.testing.assert_close(out, ref)
            errors.append(float((out - ref).abs().max()))
    g.reset()
    for straight, _ in plain:
        straight.reset()
    print(name, max(errors), flush=True)
    return dict(
        name=name,
        checkpoint=visible.LOCK[name],
        input_shape=list(x.shape),
        output_shape=list(out.shape),
        max_abs=errors,
        route_max_abs=routing_errors,
        route="separate" if split else "torch.cond",
    )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--root", type=Path, default=Path(".cache/visible"))
    args = parser.parse_args()
    if (
        not __debug__
        or os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") != "0"
        or not torch.backends.mps.is_available()
    ):
        parser.error("Use MPS with assertions and PYTORCH_ENABLE_MPS_FALLBACK=0")
    import transformers

    torch.set_num_threads(1)
    torch.manual_seed(117)
    pool = graph_pool_handle()
    results = [
        check(name, args.root, pool)
        for name in ("distil", "tiny", "fr", "bart", "regs")
    ]
    args.output.write_text(
        json.dumps(
            dict(
                torch=torch.__version__,
                torch_revision=torch.version.git_version,
                transformers=transformers.__version__,
                implicit_fallback=False,
                seed=117,
                rows=results,
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
