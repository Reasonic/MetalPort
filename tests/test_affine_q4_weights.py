"""CPU checks for the benchmark's independent checkpoint reader."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from validation.affine_reuse.weights import Checkpoint, unpack


class Q4ReadTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)
        data = bytearray()
        header = {}
        for field, dtype, values in [
            (
                "weight",
                "U32",
                np.array([[0] * 8, [0xFEDCBA98] * 8], "<u4").reshape(2, 1, 8),
            ),
            ("scales", "BF16", np.array([0x4000, 0x3F00], "<u2").reshape(2, 1, 1)),
            ("biases", "BF16", np.array([0x3F80, 0xBF80], "<u2").reshape(2, 1, 1)),
        ]:
            start = len(data)
            data.extend(values.tobytes())
            header["language_model.model.layers.7.test." + field] = dict(
                dtype=dtype, shape=values.shape, data_offsets=[start, len(data)]
            )
        shard = "model.safetensors"
        index = dict(weight_map=dict.fromkeys(header, shard))
        (self.path / "model.safetensors.index.json").write_text(json.dumps(index))
        enc = json.dumps(header).encode()
        (self.path / shard).write_bytes(len(enc).to_bytes(8, "little") + enc + data)
        config = dict(quantization=dict(group_size=64, bits=4, mode="affine"))
        (self.path / "config.json").write_text(json.dumps(config))
        self.c = Checkpoint(self.path, 7)

    def test_expert_slice(self):
        a = unpack(self.c.read("test", 0))
        b = unpack(self.c.read("test", 1))
        np.testing.assert_array_equal(a, np.ones((1, 64)))
        np.testing.assert_array_equal(b, np.tile(np.arange(8, 16) / 2 - 1, (1, 8)))
        np.testing.assert_array_equal(unpack(self.c.read("test")), np.stack([a, b]))
        self.assertEqual(len(self.c.hashes), 9)

    def test_invalid(self):
        for i in (-1, 2):
            with self.assertRaises(IndexError):
                self.c.read("test", i)
        self.c.config["bits"] = 8
        with self.assertRaises(ValueError):
            self.c.read("test", 0)
        self.c.config["bits"] = 4
        shard = self.path / "model.safetensors"
        shard.write_bytes(shard.read_bytes()[:-1])
        with self.assertRaises(ValueError):
            self.c.read("test", 0)
