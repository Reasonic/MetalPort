"""Collective agreement and scope restoration for the ordered diagnostic."""

from datetime import timedelta
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from metalport.collectives import staged_gloo
from metalport.ordered_rows import ordered_row_projections
from metalport.runtime import Unsupported


class Row(torch.nn.Linear):
    def forward(self, x):
        result = super().forward(x)
        dist.all_reduce(result)
        return result


def _worker(rank, path):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method="file://" + path,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=45),
    )
    try:
        with torch.inference_mode(), staged_gloo():
            net = (
                torch.nn.ModuleList([Row(13, 8, bias=False) for _ in range(2)])
                .eval()
                .to("mps")
            )
            full = torch.arange(8 * 26, device="mps", dtype=torch.float32).reshape(
                8, 26
            )
            for layer in net:
                layer.weight.copy_(full[:, rank * 13 : (rank + 1) * 13])
            x = torch.arange(3 * 26, device="mps", dtype=torch.float32).view(3, 26)
            local = x[:, rank * 13 : (rank + 1) * 13]
            for cap in (32, 4096 + rank):
                with unittest.TestCase().assertRaises(Unsupported):
                    with ordered_row_projections(net, Row, max_bytes=cap):
                        raise AssertionError("Invalid or mismatched budget accepted")
            with ordered_row_projections(net, Row) as used:
                assert used == 2 * full.nbytes
                leaked = net[0].forward
                for layer, arg in (
                    (net[rank], local),
                    (net[0], local[:, : 12 + rank]),
                    (net[1], local[: 1 + rank]),
                ):
                    with unittest.TestCase().assertRaises(Unsupported):
                        layer(arg)
                torch.testing.assert_close(net[0](local), x @ full.T, rtol=0, atol=0)
            assert all("forward" not in vars(layer) for layer in net)
            with unittest.TestCase().assertRaises(Unsupported):
                leaked(local)
            torch.testing.assert_close(net[1](local), x @ full.T, rtol=0, atol=0)
            with unittest.TestCase().assertRaises(Unsupported):
                with ordered_row_projections(net, Row, balanced=bool(rank)):
                    raise AssertionError("Inconsistent ownership accepted")
            with ordered_row_projections(
                net, Row, max_bytes=full.nbytes, balanced=True
            ) as used:
                assert used == full.nbytes
                for layer in net:
                    torch.testing.assert_close(layer(local), x @ full.T, rtol=0, atol=0)
            assert all("forward" not in vars(layer) for layer in net)
    finally:
        dist.destroy_process_group()


class OrderedProjection(unittest.TestCase):
    def test_requires_staging(self):
        with self.assertRaises(Unsupported):
            with ordered_row_projections(torch.nn.Linear(1, 1), Row):
                self.fail("Accepted missing staging scope")

    @unittest.skipUnless(
        torch.backends.mps.is_available() and dist.is_gloo_available(),
        "requires MPS and Gloo",
    )
    def test_rank_agreement(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.dict("os.environ", {"GLOO_SOCKET_IFNAME": "lo0"}),
        ):
            mp.spawn(_worker, args=(str(Path(folder) / "store"),), nprocs=2)
