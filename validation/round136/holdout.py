"""Check complete PointMLP forwards, using CPU farthest sampling in the control only."""

import sys
import json
import time
import hashlib
import statistics
from pathlib import Path
from unittest.mock import patch
import torch
import metalport
from metalport.compiler import use_compiler

ROOT = Path(".cache/round136").resolve()


def sample(x, m):
    xyz = x.cpu()
    b, n, _ = xyz.shape
    idx = torch.zeros(b, m, dtype=torch.int32, device="cpu")
    best = torch.full((b, n), 1e10, device="cpu")
    valid = xyz.square().sum(-1) > 1e-3
    for i in range(1, m):
        pt = xyz[torch.arange(b, device="cpu"), idx[:, i - 1].long()]
        best = torch.minimum(best, (xyz - pt[:, None]).square().sum(-1))
        idx[:, i] = best.masked_fill(~valid, -1).argmax(-1)
    return idx.to(x.device)


@torch.inference_mode()
def run(mode):
    torch.manual_seed(136)
    sys.path.insert(0, str(ROOT))
    with use_compiler(), metalport.enable("mps", root=ROOT, placement=mode) as state:
        import classification_ModelNet40 as cls
        import classification_ScanObjectNN as scan
        import part_segmentation as seg
        from pointnet2_ops import pointnet2_utils

        rows = {}
        for name, factory in [
            ("modelnet40", cls.pointMLP),
            ("scanobjectnn_elite", scan.pointMLPElite),
            ("parts", seg.pointMLP),
        ]:
            print(name, flush=True)
            model = (
                factory(**({"num_classes": 15} if name == "scanobjectnn_elite" else {}))
                .eval()
                .to("mps")
            )
            args = (
                [(torch.rand(1, 3, 1024, device="cpu") + 0.1).to("mps")]
                if name != "parts"
                else [
                    (torch.rand(*shape, device="cpu") + 0.1).to("mps")
                    for shape in [(1, 3, 2048), (1, 3, 2048), (1, 16)]
                ]
            )
            with patch.object(pointnet2_utils, "furthest_point_sample", sample):
                expected = model(*args).cpu()
            elapsed = []
            prior = state.counts["compiler/llvm_metal"]
            for _ in range(4):
                torch.mps.synchronize()
                start = time.perf_counter()
                out = model(*args)
                torch.mps.synchronize()
                elapsed.append((time.perf_counter() - start) * 1000)
                assert out.is_mps
                torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)
            launches = state.counts["compiler/llvm_metal"] - prior
            assert launches == 16, launches
            rows[name] = dict(
                shape=list(out.shape),
                max_error=0,
                launches_per_pass=launches // 4,
                sha256=hashlib.sha256(out.cpu().numpy().tobytes()).hexdigest(),
                warm_ms=elapsed[1:],
                median_ms=statistics.median(elapsed[1:]),
            )
        return rows


if __name__ == "__main__":
    from validation.round136.fetch import inputs

    inputs()
    Path(sys.argv[1]).write_text(json.dumps(run(sys.argv[2]), indent=2) + "\n")
