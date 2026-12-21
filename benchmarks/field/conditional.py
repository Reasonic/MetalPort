"""Route a pretrained encoder's attention over all keys or a dynamic subset."""

import argparse
import json
import os
from pathlib import Path
from unittest.mock import patch

import torch
import transformers
from torch.export import Dim
from torch.nn import functional as F

from benchmarks.field.routed import LOCK, pretrained
from metalport.benchmark import runtime_info
from metalport.graph import capture_dynamic
from metalport.graph_state import _checked_index
from metalport.runtime import Unsupported, session


class RoutedPool(torch.nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone

    def forward(self, data, query, ids, subset):
        hidden = self.backbone(data, return_dict=False)[0].unsqueeze(1)

        def pool(q, bank, selected):
            keys = bank.index_select(2, selected)
            return F.scaled_dot_product_attention(q, keys, keys)

        def full(q, bank, selected):
            return F.scaled_dot_product_attention(q, bank, bank)

        return torch.cond(subset, pool, full, (query.unsqueeze(1), hidden, ids))


@torch.inference_mode()
def check(name, root, fuse, boundary=False):
    torch.manual_seed(453937 if boundary else 3111)
    retrieval, batches, shapes, _ = pretrained(name, root)
    model = RoutedPool(retrieval.model).eval()
    flag = torch.tensor(True, device="mps")
    graph = capture_dynamic(
        model,
        (*batches[0], torch.arange(4, device="mps"), flag),
        (*shapes, {0: Dim("selected", min=2, max=32)}, {}),
        fuse_attention=fuse,
    )
    # Never send an intentionally bad index to a build without this guard.
    routes = [
        node
        for sub in graph.program.modules()
        if sub is not graph.program and isinstance(sub, torch.fx.GraphModule)
        for node in sub.graph.nodes
        if node.target == torch.ops.aten.index_select.default and node.args[1] == 2
    ]
    assert len(routes) == 1 and routes[0].args[2].target is _checked_index
    worst = 0.0
    rejected = 0
    misses = 0
    for j, (x, q) in enumerate(batches):
        bank = model.backbone(x, return_dict=False)[0].unsqueeze(1)
        if boundary:
            # Duplicate valid keys test their softmax weight at tile boundaries.
            n = (32, 2, 31, 17, 16)[j]
            ids = torch.randint(bank.size(2), (n,), device="mps")
            ids[0] = ids[-1] = bank.size(2) - 1
            invalid = ids.clone()
            invalid[j % n] = -1 if j % 2 == 0 else bank.size(2)
        else:
            ids = torch.randperm(bank.size(2), device="mps")[: 2 + j]
            invalid = ids.clone()
            invalid[-1] = bank.size(2)
        # Never invoke the original module from replay. A bad index in the
        # unused operand list must have no effect on the full-bank path.
        with patch.object(model.backbone, "forward", side_effect=AssertionError):
            try:
                graph.replay(x, q, invalid, flag)
            except Unsupported as exc:
                assert "out of bounds" in str(exc), str(exc)
                rejected += 1
            else:
                raise AssertionError("Missing bounds check")
            for sel in (False, True):
                kv = bank.index_select(2, ids) if sel else bank
                expected = F.scaled_dot_product_attention(q.unsqueeze(1), kv, kv)
                actual = graph.replay(
                    x, q, ids if sel else invalid, flag if sel else ~flag
                )
                error = float((actual - expected).abs().amax())
                worst = max(worst, error)
                tol = 5e-5 if fuse in (True, "sdpa") else 0
                assert actual.shape == expected.shape and actual.dtype == expected.dtype
                assert torch.isfinite(actual).all() and torch.isfinite(expected).all()
                misses += int(not torch.allclose(actual, expected, rtol=tol, atol=tol))
    assert rejected == len(batches) and graph.replays == 2 * len(batches)
    if fuse == "sdpa":
        assert graph.fusions == 2 and graph.native_sdpa_sites == 0
    elif fuse is True:
        assert graph.fusions >= 2 and graph.native_sdpa_sites == 0
    else:
        assert graph.native_sdpa_sites >= 2
    return dict(
        model=name,
        fuse=fuse,
        fusions=graph.fusions,
        native=graph.native_sdpa_sites,
        checked_indices=graph.checked_indices,
        replays=graph.replays,
        rejected=rejected,
        max_abs_error=worst,
        misses=misses,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "root", type=Path, help="routing-lock.json checkpoint directories"
    )
    parser.add_argument("output", type=Path)
    parser.add_argument("--full", action="store_true", help="Also test full fusion")
    parser.add_argument(
        "--boundary",
        action="store_true",
        help="Alternate seed, repeated keys and selection widths up to 32",
    )
    args = parser.parse_args()
    if (
        not __debug__
        or not torch.backends.mps.is_available()
        or os.getenv("PYTORCH_ENABLE_MPS_FALLBACK", "0") != "0"
    ):
        parser.error("Requires MPS, assertions and no implicit fallback")
    torch.set_num_threads(1)
    rows = []
    modes = [False, "auto", "sdpa"]
    if args.full:
        modes.append(True)
    for name in LOCK:
        for fuse in modes:
            with session("mps") as stats:
                row = check(name, args.root, fuse, args.boundary)
            row.update(
                bounded_products=stats["compiler/fused_baddbmm"],
                fused_calls=stats["compiler/fused_region"],
            )
            print(row, flush=True)
            rows.append(row)
        torch.mps.empty_cache()
    report = dict(
        software=runtime_info(torch),
        transformers=transformers.__version__,
        implicit_fallback=False,
        rows=rows,
    )
    if args.boundary:
        report.update(seed=453937, widths=[32, 2, 31, 17, 16])
    with args.output.open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    if any(row["misses"] for row in rows):
        raise SystemExit("One or more replays exceeded tolerance")


if __name__ == "__main__":
    main()
