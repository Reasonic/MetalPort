"""Offline contract checks. No accelerator, ONNX installation or network required."""

import copy
import unittest
from benchmarks.field.engine_contract import compare
from benchmarks.field.rank_contract import manifest, verify


class Contracts(unittest.TestCase):
    def test_shard_ownership(self):
        for key in ("qkv", "out", "embed"):
            rows = manifest()
            if key == "embed":
                rows[1]["replicas"] = []
            else:
                rows[1]["owned"][key] = rows[0]["owned"][key]
            with self.assertRaises(AssertionError):
                verify(rows)

    def test_output_bytes(self):
        gold = {"scores": {"shape": [1, 2], "dtype": "<f4", "bytes": "AAAAAAAAgD8="}}
        compare(gold, copy.deepcopy(gold))
        for key, value in [
            ("shape", [2, 1]),
            ("bytes", "AAAAAAEAgD8="),
            ("dtype", "<i4"),
        ]:
            changed = copy.deepcopy(gold)
            changed["scores"][key] = value
            with self.assertRaises(ValueError):
                compare(gold, changed)
