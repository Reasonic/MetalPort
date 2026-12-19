"""Replay pretrained classifiers with stochastic inputs and late cache failures."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import torch
from torch.export import Dim
from torchvision import models

from metalport.benchmark import runtime_info
from metalport.graph import capture_dynamic
from metalport.runtime import Unsupported

from .portfolio_models import MODELS


class Stochastic(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x, history, selection):
        # The classifier is in eval mode. Only this wrapper introduces noise.
        images = x + torch.randn_like(x) * 0.01
        scores = self.model(images)
        masked = torch.nn.functional.dropout(scores, p=0.2, training=True)
        history.lerp_(masked, 0.25)
        return scores, masked, history.index_select(1, selection)


@torch.inference_mode()
def check(args, name, mode):
    path = args.cache / Path(models.get_model_weights(name).DEFAULT.url).name
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    assert sha.startswith(path.stem.rsplit("-", 1)[-1])
    model = models.get_model(name, weights=None)
    model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    net = Stochastic(model).eval().to("mps")
    batch = Dim("batch", min=1, max=4)
    good = torch.tensor([0, 7, 99, 999], device="mps")
    bad = torch.tensor([0, 7, 99, 1000], device="mps")
    cpu = torch.Generator().manual_seed(args.seed)

    def inputs(n):
        x = torch.randn(n, 3, 224, 224, generator=cpu).to("mps")
        history = torch.randn(n, 1000, generator=cpu).to("mps")
        return x, history

    graph = capture_dynamic(
        net,
        (*inputs(2), good),
        ({0: batch}, {0: batch}, {}),
        mutable_inputs=(1,),
        state_mode=mode,
    )
    torch.mps.manual_seed(args.seed)
    reference = torch.mps.get_rng_state()
    torch.mps.manual_seed(args.seed + 1)
    graph.manual_seed(args.seed)
    for i in range(args.repeat):
        x, history = inputs((1, 4, 2, 3)[i % 4])
        before = history.clone()
        torch.rand(i % 13 + 1, device="mps")
        outside = torch.mps.get_rng_state()
        try:
            graph.replay(x, history, bad)
        except Unsupported as exc:
            assert "out of bounds" in str(exc)
        else:
            raise AssertionError("Invalid history read was accepted")
        assert torch.equal(history, before)
        assert torch.equal(torch.mps.get_rng_state(), outside)
        result = graph.replay(x, history, good)
        assert torch.equal(torch.mps.get_rng_state(), outside)
        torch.mps.set_rng_state(reference)
        expected = net(x, before, good)
        reference = torch.mps.get_rng_state()
        torch.mps.set_rng_state(outside)
        for actual, target in zip((*result, history), (*expected, before), strict=True):
            torch.testing.assert_close(actual, target, rtol=0, atol=0)
    assert graph.replays == args.repeat
    return dict(
        name=name, state=mode, sha256=sha, exact=graph.replays, restored=args.repeat
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--cache", type=Path, default=Path(".cache/portfolio/weights"))
    parser.add_argument("--repeat", type=int, default=8)
    parser.add_argument("--seed", type=int, default=945831)
    args = parser.parse_args()
    assert args.repeat > 0 and os.getenv("PYTORCH_ENABLE_MPS_FALLBACK") == "0"
    torch.set_num_threads(1)
    data = dict(
        software=runtime_info(torch), seed=args.seed, implicit_fallback=False, rows=[]
    )
    for name in MODELS:
        for mode in ("staged", "journal"):
            row = check(args, name, mode)
            data["rows"].append(row)
            args.out.write_text(json.dumps(data, indent=2) + "\n")
            print(name, mode, row["exact"], flush=True)


if __name__ == "__main__":
    main()
