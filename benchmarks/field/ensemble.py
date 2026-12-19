"""Accumulate repeated image predictions through two independent mutable buffers."""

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
from metalport.runtime import Unsupported, session
from .portfolio_models import MODELS


class Ensemble(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, images, group, probabilities, histogram, query):
        scores = self.model(images).softmax(-1)
        probabilities.index_add_(0, group, scores)
        top = scores.topk(5).indices
        ids = (group[:, None] * 1000 + top).flatten()
        histogram.scatter_add_(0, ids, torch.ones_like(ids, dtype=torch.int32))
        return scores, probabilities.index_select(0, query)


@torch.inference_mode()
def check(args, name):
    path = args.cache / Path(models.get_model_weights(name).DEFAULT.url).name
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    assert sha.startswith(path.stem.rsplit("-", 1)[-1])
    model = models.get_model(name, weights=None)
    model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    net = Ensemble(model).eval().to("mps")
    cpu = torch.Generator().manual_seed(args.seed)

    def batch(n):
        x = torch.randn(n, 3, 224, 224, generator=cpu)
        ids = torch.randint(0, 6, (n,), generator=cpu)
        ids[-1] = ids[0]
        return x.to("mps"), ids.to("mps")

    probs = torch.zeros(6, 1000, device="mps")
    votes = torch.zeros(6000, device="mps", dtype=torch.int32)
    query = torch.tensor([0, 1, 4], device="mps")
    n = Dim("batch", min=1, max=6)
    graph = capture_dynamic(
        net,
        (*batch(3), probs, votes, query),
        ({0: n}, {0: n}, {}, {}, {}),
        mutable_inputs=(2, 3),
        state_mode="journal",
    )
    ref_probs = probs.cpu().double()
    ref_votes = votes.cpu().view(6, 1000).clone()
    maximum = 0.0
    rejected = 0
    with session("mps") as stats:
        for turn in range(args.repeat):
            x, ids = batch(1 + turn % 6)
            before = probs.clone(), votes.clone()
            try:
                graph.replay(x, ids, probs, votes, query + 2)
            except Unsupported as exc:
                assert "index" in str(exc).lower()
                rejected += 1
            else:
                raise AssertionError("accepted out-of-range query")
            assert torch.equal(before[0], probs) and torch.equal(before[1], votes)
            actual, selected = graph.replay(x, ids, probs, votes, query)
            reference = net.model(x).softmax(-1)
            assert torch.equal(actual, reference) and torch.equal(
                selected, probs.index_select(0, query)
            )
            for g, p, classes in zip(
                ids.tolist(),
                reference.cpu().double(),
                reference.topk(5).indices.cpu(),
                strict=True,
            ):
                ref_probs[g] += p
                ref_votes[g, classes] += 1
            torch.testing.assert_close(
                votes.cpu().view_as(ref_votes), ref_votes, rtol=0, atol=0
            )
            value = probs.cpu().double()
            torch.testing.assert_close(value, ref_probs, rtol=1e-5, atol=1e-7)
            maximum = max(maximum, float((value - ref_probs).norm() / ref_probs.norm()))
        assert graph.replays == rejected == args.repeat
        assert stats["graph/journal_span"] >= args.repeat * 4
    return dict(
        model=name,
        sha256=sha,
        rejected=rejected,
        exact=graph.replays,
        votes=int(ref_votes.sum()),
        maximum_relative=maximum,
        spans=stats["graph/journal_span"],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--seed", type=int, default=2815029)
    p.add_argument("--cache", type=Path, default=Path(".cache/portfolio/weights"))
    p.add_argument("--repeat", type=int, default=36)
    args = p.parse_args()
    assert (
        __debug__
        and args.repeat > 0
        and os.getenv("PYTORCH_ENABLE_MPS_FALLBACK") == "0"
    )
    torch.set_num_threads(1)
    report = dict(
        software=runtime_info(torch), seed=args.seed, implicit_fallback=False, rows=[]
    )
    for name in MODELS:
        row = check(args, name)
        print(name, row["exact"], flush=True)
        report["rows"].append(row)
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
