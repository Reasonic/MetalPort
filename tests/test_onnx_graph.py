"""Optional graph import and external-reference validation."""

from importlib.util import find_spec
from pathlib import Path
import tempfile
import unittest

import torch

from metalport.runtime import Unsupported


@unittest.skipUnless(find_spec("onnx"), "needs optional ONNX dependency")
class Interchange(unittest.TestCase):
    def test_position_counters(self):
        from metalport.onnx_graph import _run

        axis = torch.tensor(-1, dtype=torch.int32)
        mask = torch.tensor([[True, False, True]])
        ids = _run("Cast", {"to": 6}, (mask,))
        self.assertEqual(ids.dtype, torch.int32)
        counts = _run("CumSum", {}, (ids, axis))
        self.assertEqual(counts.tolist(), [[1, 1, 2]])
        self.assertEqual(counts.dtype, ids.dtype)
        for attrs in ({"reverse": 1}, {"exclusive": 1}):
            with self.assertRaises(Unsupported):
                _run("CumSum", attrs, (ids, axis))
        for bad in (torch.tensor(2), torch.tensor(0.0), torch.tensor([1])):
            with self.assertRaises(Unsupported):
                _run("CumSum", {}, (ids, bad))

    @unittest.skipUnless(torch.backends.mps.is_available(), "requires MPS")
    def test_temporal_features(self):
        from metalport.onnx_graph import _run

        x = torch.arange(48, dtype=torch.float32).reshape(2, 2, 12)
        weight = torch.arange(12, dtype=torch.float32).view(4, 1, 3)
        attrs = dict(kernel_shape=[3], strides=[2], pads=[1, 1])
        result = _run("Conv", dict(attrs, group=2), (x.to("mps"), weight.to("mps")))
        expected = torch.nn.functional.conv1d(x, weight, stride=2, padding=1, groups=2)
        torch.testing.assert_close(result.cpu(), expected)
        pooled = _run("MaxPool", attrs, (result,))
        torch.testing.assert_close(
            pooled.cpu(), torch.nn.functional.max_pool1d(expected, 3, 2, 1)
        )
        with self.assertRaises(Unsupported):
            _run("MaxPool", dict(attrs, pads=[0, 1]), (result,))

    @unittest.skipUnless(torch.backends.mps.is_available(), "requires MPS")
    def test_indexed_embeddings(self):
        from metalport.onnx_graph import _run

        table = torch.arange(12, dtype=torch.float32).view(3, 4)
        ids = torch.tensor([[0, -1], [-3, 1]])
        mps = table.to("mps")
        lookup = _run("Gather", {}, (mps, ids))
        self.assertTrue(lookup.is_mps)
        torch.testing.assert_close(lookup.cpu(), table[ids])
        columns = _run("GatherElements", {"axis": -1}, (mps, ids))
        torch.testing.assert_close(columns.cpu(), table[:2].gather(1, ids % 4))
        for op in ("Gather", "GatherElements"):
            for bad in (
                ids + 4,
                ids - 4,
                ids.float(),
                torch.zeros(65537, dtype=torch.long),
            ):
                with self.assertRaises(Unsupported):
                    _run(op, {}, (mps, bad))

    def make(self, folder, op, *, version=17, external=False):
        import onnx
        from onnx import helper as H

        x = H.make_tensor_value_info("input", onnx.TensorProto.FLOAT, ["batch", 2])
        y = H.make_tensor_value_info("output", onnx.TensorProto.FLOAT, ["batch", 2])
        w = H.make_tensor("w", onnx.TensorProto.FLOAT, [2, 2], [1.0, 2.0, 3.0, 4.0])
        if external:
            w.data_location = onnx.TensorProto.EXTERNAL
            entry = w.external_data.add()
            entry.key = "location"
            entry.value = "absent.weights"
        node = H.make_node(op, ["input", "w"], ["output"])
        graph = H.make_graph([node], "projection", [x], [y], [w])
        model = H.make_model(graph, opset_imports=[H.make_opsetid("", version)])
        path = Path(folder) / "projection.onnx"
        path.write_bytes(model.SerializeToString())
        return path

    def test_reject_unsupported(self):
        from metalport.onnx_graph import ONNXGraph

        with tempfile.TemporaryDirectory() as folder:
            for op, version, external in (
                ("Add", 15, False),
                ("CustomPlugin", 17, False),
                ("MatMul", 17, True),
            ):
                with self.subTest(op=op), self.assertRaises(Unsupported):
                    ONNXGraph(self.make(folder, op, version=version, external=external))
            with self.assertRaises(Unsupported):
                ONNXGraph(Path(folder) / "model.plan")

    def test_window_mask_comparison_and_casts(self):
        from metalport.onnx_graph import _run

        pos = torch.arange(56)
        mask = _run("GreaterOrEqual", {}, (pos, torch.tensor(49)))
        self.assertTrue(
            torch.equal(_run("Cast", {"to": 7}, (mask,)), (pos >= 49).long())
        )
        if torch.backends.mps.is_available():
            pixels = _run("Cast", {"to": 1}, (mask,))
            self.assertTrue(pixels.is_mps)
            self.assertTrue(torch.equal(pixels.cpu(), mask.float()))
        too_many = torch.arange(257)
        for op in ("Equal", "GreaterOrEqual"):
            with self.assertRaises(Unsupported):
                _run(op, {}, (too_many, too_many[:, None]))
        with self.assertRaises(Unsupported):
            _run("Cast", {"to": 7}, (torch.ones(65537, dtype=torch.bool),))

    def test_bounded_shape_ops(self):
        from metalport.onnx_graph import _run

        x = torch.arange(8).reshape(2, 4)
        args = tuple(torch.tensor([n]) for n in (7, -9, 1, -1))
        self.assertTrue(torch.equal(_run("Slice", {}, (x, *args)), x.flip(1)))
        for start, stop, step in ((0, 80_000, 1), (0, 3, 0)):
            with self.assertRaises(Unsupported):
                _run("Range", {}, tuple(torch.tensor(n) for n in (start, stop, step)))
        with self.assertRaises(Unsupported):
            _run(
                "ConstantOfShape", {"value": (0, torch.int64)}, (torch.tensor([65537]),)
            )

    @unittest.skipUnless(torch.backends.mps.is_available(), "requires MPS")
    def test_window_indices(self):
        from metalport.onnx_graph import _run

        x = torch.zeros(2, 3, 4, device="mps")
        updates = torch.arange(8, dtype=torch.float32, device="mps").view(2, 4)
        valid = torch.tensor([[0, 2], [1, -2]])
        result = _run("ScatterND", {}, (x, valid, updates))
        expected = torch.zeros_like(x, device="cpu")
        expected[0, 2], expected[1, 1] = updates.cpu()
        self.assertTrue(torch.equal(result.cpu(), expected))
        for bad in ([[0, 2], [0, -1]], [[2, 1], [0, 2]], [[0, -4], [1, 1]]):
            with self.assertRaises(Unsupported):
                _run("ScatterND", {}, (x, torch.tensor(bad), updates))
        self.assertEqual(torch.count_nonzero(x).item(), 0)

    @unittest.skipUnless(torch.backends.mps.is_available(), "requires MPS")
    def test_project(self):
        from metalport.onnx_graph import ONNXGraph

        with tempfile.TemporaryDirectory() as folder:
            program = ONNXGraph(self.make(folder, "MatMul"))
        for b in (3, 1, 7):
            x = torch.arange(b * 2, device="mps", dtype=torch.float32).view(b, 2)
            expected = x.cpu() @ torch.tensor([[1.0, 2.0], [3.0, 4.0]])
            result = program(x)
            self.assertTrue(result.is_mps and torch.equal(result.cpu(), expected))
        for invalid in (x.cpu(), x.half(), x[:, :1]):
            with self.assertRaises(Unsupported):
                program(invalid)
