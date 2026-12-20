"""Operator and guard checks for volumetric and dense image inference."""

from importlib.util import find_spec
from pathlib import Path
import tempfile
import unittest

import torch
from torch.nn import functional as F

from metalport.onnx_graph import ONNXGraph, _run
from metalport.runtime import Unsupported


@unittest.skipUnless(torch.backends.mps.is_available(), "MPS")
class Volume(unittest.TestCase):
    @torch.inference_mode()
    def test_pool(self):
        g = torch.Generator().manual_seed(5504)
        x = torch.randn(2, 3, 9, 13, 11, generator=g)
        for dim in (1, 2, 3):
            sample = (
                x.reshape(2, 3, -1, *x.shape[6 - dim :]) if dim > 1 else x.flatten(2)
            )
            for included in (0, 1):
                attrs = dict(
                    strides=[2] * dim,
                    kernel_shape=[3] * dim,
                    pads=[1] * dim * 2,
                    count_include_pad=included,
                )
                expected = (F.avg_pool1d, F.avg_pool2d, F.avg_pool3d)[dim - 1](
                    sample, 3, 2, 1, count_include_pad=bool(included)
                )
                actual = _run("AveragePool", attrs, (sample.to("mps"),))
                torch.testing.assert_close(actual.cpu(), expected)
        for bad in (
            {"ceil_mode": 1},
            {"count_include_pad": 2},
            {"pads": [1, 0, 0, 0, 0, 0]},
        ):
            with self.assertRaises(Unsupported):
                _run("AveragePool", {**attrs, **bad}, (x.to("mps"),))

    @torch.inference_mode()
    def test_pad_resize(self):
        x = torch.arange(48, dtype=torch.float32).reshape(1, 2, 3, 4, 2)
        pad = torch.tensor([0, 2, 0, 1, 0, 0, 0, 1, 0, 0])
        y = _run("Pad", {}, (x.to("mps"), pad))
        torch.testing.assert_close(y.cpu(), F.pad(x, (0, 0, 1, 0, 0, 1, 2, 0)))
        sizes = torch.tensor([1, 2, 9, 7])
        image = x.flatten(-2)
        args = (image.to("mps"), None, None, sizes)
        out = _run("Resize", {"mode": b"linear"}, args)
        torch.testing.assert_close(
            out.cpu(),
            F.interpolate(image, size=(9, 7), mode="bilinear", align_corners=False),
        )
        with self.assertRaises(Unsupported):
            _run(
                "Resize",
                {"mode": b"linear", "coordinate_transformation_mode": b"asymmetric"},
                args,
            )

    @torch.inference_mode()
    def test_inference(self):
        x = torch.randn(2, 3, 4, 6, 8)
        mean = torch.tensor([-1.0, 0.0, 2.0])
        scale = torch.tensor([1.0, 0.3, 0.2])
        args = (x, scale, -scale, mean, scale + 1.0)
        inputs = tuple(a.to("mps") for a in args)
        y = _run("BatchNormalization", {}, inputs)
        torch.testing.assert_close(
            y.cpu(), F.batch_norm(x, mean, scale + 1.0, scale, -scale)
        )
        for bad in ({"training_mode": 1}, {"epsilon": -1.0}):
            with self.assertRaises(Unsupported):
                _run("BatchNormalization", bad, inputs)

    @unittest.skipUnless(find_spec("onnx"), "ONNX")
    @torch.inference_mode()
    def test_static_table(self):
        import numpy as np
        import onnx
        from onnx import helper as h, numpy_helper as nh, TensorProto as t

        def graph(edge, slice_first):
            nodes = [h.make_node("Identity", ["ids"], ["view"])]
            init = [nh.from_array(np.zeros((edge, edge), dtype=np.int64), "ids")]
            if slice_first:
                for key, values in (("start", [0, 0]), ("end", [2, 3])):
                    init.append(nh.from_array(np.array(values, dtype=np.int64), key))
                nodes.append(h.make_node("Slice", ["view", "start", "end"], ["small"]))
            nodes.append(
                h.make_node("Gather", ["x", "small" if slice_first else "view"], ["y"])
            )
            net = h.make_graph(
                nodes,
                "table",
                [h.make_tensor_value_info("x", t.FLOAT, [2])],
                [
                    h.make_tensor_value_info(
                        "y", t.FLOAT, [2, 3] if slice_first else [edge, edge]
                    )
                ],
                initializer=init,
            )
            with tempfile.TemporaryDirectory() as root:
                path = Path(root) / "index.onnx"
                onnx.save(
                    h.make_model(net, opset_imports=[h.make_opsetid("", 17)]), path
                )
                return ONNXGraph(path)

        x = torch.tensor([2.0, 3.0], device="mps")
        torch.testing.assert_close(graph(392, True)(x).cpu(), torch.full((2, 3), 2.0))
        with self.assertRaises(Unsupported):
            graph(392, False)(x)
        with self.assertRaises(Unsupported):
            graph(513, True)
