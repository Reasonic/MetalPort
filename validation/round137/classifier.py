"""Pointcept classifiers using installed-style project imports and seeded parameters."""

import torch
import sys
import json
import hashlib
from statistics import median
from time import perf_counter
import metalport
from pathlib import Path
from unittest.mock import patch
from metalport.compiler import use_compiler

ROOT = Path(".cache/round137/Pointcept").resolve()


def control(pointops):
    # The model repeatedly requests the same neighbors in different layers.
    # Memoize only in the reference, holding coordinates alive for the key.
    saved = {}

    def knn(k, x, offset, y, new):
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

    return patch.object(pointops.utils, "knn_query", knn), patch.object(
        pointops, "farthest_point_sampling", sample
    )


@torch.inference_mode()
def run(mode):
    sys.path[:0] = [str(ROOT), str(ROOT / "libs/pointops")]
    with use_compiler(), metalport.enable("mps", root=ROOT, placement=mode) as state:
        import pointops
        from pointcept.models.point_transformer import point_transformer_cls as cls

        torch.manual_seed(137)
        data = dict(
            coord=torch.randn(4096, 3).to("mps"),
            feat=torch.randn(4096, 3).to("mps"),
            offset=torch.tensor([4096], device="mps"),
        )
        results = {}
        for depth in [26, 38, 50]:
            net = getattr(cls, "PointTransformerCls" + str(depth))().eval().to("mps")
            initial = state.counts["compiler/llvm_metal"]
            y = net(data)
            assert y.is_mps and y.shape == (1, 40)
            launches = state.counts["compiler/llvm_metal"] - initial
            assert launches > 4
            knn, sample = control(pointops)
            with knn, sample:
                ref = net(data)
            assert state.counts["compiler/llvm_metal"] == initial + launches
            torch.testing.assert_close(y, ref, rtol=1e-5, atol=1e-6)
            samples = []
            for _ in range(5):
                torch.mps.synchronize()
                start = perf_counter()
                warm = net(data)
                torch.mps.synchronize()
                samples.append(1000 * (perf_counter() - start))
                assert torch.equal(warm, y)
            assert state.counts["compiler/llvm_metal"] == initial + 6 * launches
            results[depth] = dict(
                samples_ms=samples,
                median_ms=median(samples),
                launches=launches,
                params=sum(p.numel() for p in net.parameters()),
                prediction=y.argmax().item(),
                max_error=(y - ref).abs().max().item(),
                logits_sha256=hashlib.sha256(y.cpu().numpy().tobytes()).hexdigest(),
            )
            print(depth, results[depth], flush=True)
    return results


if __name__ == "__main__":
    Path(sys.argv[1]).write_text(json.dumps(run(sys.argv[2]), indent=2) + "\n")
