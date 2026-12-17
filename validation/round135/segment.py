"""Driver for unmodified Point Transformer. Run with metalport run --compiler."""

import hashlib
import json
import os
import sys
import time
from pathlib import Path
from unittest.mock import patch

import torch
from model.pointtransformer.pointtransformer_seg import pointtransformer_seg_repro
from lib.pointops.functions import pointops


def control():
    # The model repeatedly requests the same neighbors in different layers.
    # Memoize only in the reference, holding coordinates alive for the key.
    saved = {}

    def knn(k, x, y, offset, new):
        assert len(offset) == len(new) == 1
        key = (x, y, k)
        if key not in saved:
            ref = x.cpu()
            top = [
                (p[:, None] - ref).square().sum(-1).topk(k, largest=False)
                for p in y.cpu().split(256)
            ]
            saved[key] = (
                torch.cat([i for _, i in top]).int().to(x.device),
                torch.cat([d for d, _ in top]).sqrt().to(x.device),
            )
        return saved[key]

    def sample(x, offset, new):
        assert len(offset) == len(new) == 1
        cloud = x.cpu()
        ids = [0]
        distance = torch.full((len(cloud),), 1e10)
        for _ in range(int(new[0]) - 1):
            distance = distance.minimum((cloud - cloud[ids[-1]]).square().sum(-1))
            ids.append(int(distance.argmax()))
        return torch.tensor(ids, dtype=torch.int32, device=x.device)

    return patch.multiple(pointops, knnquery=knn, furthestsampling=sample)


def main():
    if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") != "0":
        raise ValueError("Disable CPU fallback")
    torch.manual_seed(135)
    n = 4096
    net = pointtransformer_seg_repro().eval().cuda()
    params = sum(p.numel() for p in net.parameters())
    xyz = torch.randn(n, 3).cuda()
    features = torch.randn(n, 3).cuda()
    offset = torch.tensor([n], dtype=torch.int32).cuda()
    samples = []
    for _ in range(6):
        torch.cuda.synchronize()
        start = time.perf_counter()
        y = net([xyz, features, offset])
        torch.cuda.synchronize()
        samples.append(time.perf_counter() - start)
        if len(samples) == 1:
            first = y.clone()
        else:
            assert torch.equal(first, y)
    with control():
        ref = net([xyz, features, offset])
    assert y.shape == (n, 13) and y.is_mps
    y, ref = y.cpu(), ref.cpu()
    diff = y - ref
    data = dict(
        parameters=params,
        weights="initialized",
        points=n,
        classes=y.size(1),
        forward_s=samples,
        logits_sha256=hashlib.sha256(y.numpy().tobytes()).hexdigest(),
        top1=int((y.argmax(-1) == ref.argmax(-1)).sum()),
        max_abs=float(diff.abs().max()),
        relative_l2=float(diff.norm() / ref.norm()),
    )
    print(data)
    torch.testing.assert_close(y, ref, atol=1e-5, rtol=1e-5)
    Path(sys.argv[1]).write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
