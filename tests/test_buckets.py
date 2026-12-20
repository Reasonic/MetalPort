"""Packed group shape, overlap and scope boundaries."""

import unittest
from unittest.mock import patch

import torch
import torch.distributed as dist

from metalport.collectives import _buckets, staged_gloo


class Buckets(unittest.TestCase):
    def test_disjoint_slices(self):
        flat = torch.arange(48, dtype=torch.float32)
        params = [flat[:5], flat[5:16].view(1, 11)]
        rows = [[flat[i : i + 5], flat[i + 5 : i + 16].view(1, 11)] for i in (16, 32)]
        self.assertTrue(_buckets(params, rows, 2))
        self.assertTrue(_buckets(params, None, 2))
        self.assertFalse(_buckets(params, [rows[0]] * 2, 2))
        self.assertFalse(_buckets(params, [params, *rows[1:]], 2))
        for bad in (
            [],
            [flat[:6], flat[5:]],
            [flat[:5], flat[5:].half()],
            [None],
            [flat[:0]],
            [flat[::2]],
        ):
            self.assertFalse(_buckets(bad, None, 2))
        self.assertFalse(
            _buckets(params, [rows[0], [rows[1][0], rows[1][1].flatten()]], 2)
        )

    def test_restores(self):
        reduce, gather = dist.all_reduce_coalesced, dist.all_gather_coalesced
        with patch("metalport.collectives._group", return_value=(0, 2, lambda: None)):
            with staged_gloo():
                self.assertIsNot(dist.all_reduce_coalesced, reduce)
                self.assertIsNot(dist.all_gather_coalesced, gather)
        self.assertIs(dist.all_reduce_coalesced, reduce)
        self.assertIs(dist.all_gather_coalesced, gather)
