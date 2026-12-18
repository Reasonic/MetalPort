"""Pretrained torchvision integration checks for the fixed ATen replay backend."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import torch
from torchvision import models

from metalport.graph import capture_with_backend
from metalport.runtime import Unsupported

MODELS = (
    "squeezenet1_1",
    "mobilenet_v2",
    "shufflenet_v2_x0_5",
    "mnasnet0_5",
    "resnet18",
    "efficientnet_b0",
    "mobilenet_v3_small",
)


@torch.inference_mode()
def check(name, cache, ranking=False):
    url = models.get_model_weights(name).DEFAULT.url
    path = cache / Path(url).name
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest.startswith(path.stem.rsplit("-", 1)[-1])
    m = models.get_model(name, weights=None)
    m.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    m = m.eval().to("mps")
    rng = torch.Generator().manual_seed(54131)
    x = torch.randn(1, 3, 224, 224, generator=rng).to("mps")
    calls = []

    def forward(x):
        calls.append(1)
        logits = m(x)
        if ranking:
            scores, indices = logits.topk(5, dim=1)
            return logits, scores, indices, logits.gather(1, indices)
        return logits

    result = dict(name=name, sha256=digest, passed=0)
    try:
        g, y = capture_with_backend("aten", forward, x)
        for _ in range(3):
            x.copy_(torch.randn(x.shape, generator=rng))
            g.replay()
            ref = m(x)
            if ranking:
                expected, ids = ref.topk(5, dim=1)
                torch.testing.assert_close(y[1], expected, rtol=0, atol=0)
                torch.testing.assert_close(y[2], ids, rtol=0, atol=0)
                torch.testing.assert_close(y[3], ref.gather(1, ids), rtol=0, atol=0)
                result["topk"] = 5
            logits = y[0] if ranking else y
            assert (
                logits.shape == (1, 1000) and calls == [1] and torch.isfinite(ref).all()
            )
            torch.testing.assert_close(logits, ref, rtol=0, atol=0)
            result["passed"] += 1
    except Unsupported as exc:
        result["error"] = str(exc)[:130]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--cache", type=Path, default=Path(".cache/portfolio/weights"))
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument(
        "--ranking",
        action="store_true",
        help="Replay top-5 values, class IDs and gather",
    )
    args = parser.parse_args()
    if (
        not __debug__
        or not torch.backends.mps.is_available()
        or os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") != "0"
    ):
        parser.error("Requires assertions and MPS with fallback disabled")
    rows = []
    for name in MODELS:
        if args.fetch:
            url = models.get_model_weights(name).DEFAULT.url
            args.cache.mkdir(parents=True, exist_ok=True)
            path = args.cache / Path(url).name
            if not path.exists():
                torch.hub.download_url_to_file(
                    url, str(path), hash_prefix=path.stem.rsplit("-", 1)[-1]
                )
        row = check(name, args.cache, args.ranking)
        print(name, row["passed"], row.get("error", ""), flush=True)
        rows.append(row)
    args.dest.write_text(json.dumps(rows, indent=2) + "\n")
    if any(row["passed"] != 3 for row in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
