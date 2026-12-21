"""Exact portable ONNX fixture for an external TensorRT comparison."""

import argparse, base64, hashlib, json
from pathlib import Path


def encode(x):
    return dict(
        shape=list(x.shape),
        dtype=x.dtype.str,
        bytes=base64.b64encode(x.tobytes(order="C")).decode(),
    )


def compare(expected, actual):
    if expected != actual:
        raise ValueError("Tensor metadata or bytes differ")


def build():
    import numpy as np
    import onnx
    from onnx import helper as h, TensorProto as T
    import onnxruntime as ort

    spec = h.make_tensor_value_info
    weight = np.array([[1.0, -2.0], [3.0, 0.5], [-1.0, 1.0]], dtype="<f4")
    graph = h.make_graph(
        [
            h.make_node("MatMul", ["features", "projection"], ["z"]),
            h.make_node("Relu", ["z"], ["scores"]),
        ],
        "exact_projection",
        [spec("features", T.FLOAT, ["rows", 3])],
        [spec("scores", T.FLOAT, ["rows", 2])],
        [onnx.numpy_helper.from_array(weight, "projection")],
    )
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=9)
    onnx.checker.check_model(model)
    buf = model.SerializeToString()
    session = ort.InferenceSession(buf, providers=["CPUExecutionProvider"])
    rows = []
    for n in (1, 4, 9):
        x = (np.arange(3 * n, dtype="<f4").reshape(n, 3) - 5) / 4
        row = dict(
            inputs={"features": encode(x)},
            outputs={"scores": encode(np.maximum(x @ weight, 0))},
        )

        def run():
            (y,) = session.run(["scores"], {"features": x})
            return {"scores": encode(y)}

        compare(row["outputs"], run())
        (y,) = session.run(["scores"], {"features": x})
        y[0, 0] = np.nextafter(y[0, 0], np.float32(np.inf))
        try:
            compare(row["outputs"], {"scores": encode(y)})
        except ValueError:
            pass
        else:
            raise AssertionError("Accepted a one-ULP change")
        rows.append(row)
    return dict(
        onnx=onnx.__version__,
        onnxruntime=ort.__version__,
        provider="CPUExecutionProvider",
        precision="FP32",
        plugins=[],
        profiles={"features": {"min": [1, 3], "opt": [4, 3], "max": [9, 3]}},
        sha256=hashlib.sha256(buf).hexdigest(),
        model_base64=base64.b64encode(buf).decode(),
        cases=rows,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("fixture", type=Path)
    p.add_argument(
        "--compare",
        type=Path,
        help="External JSON with model SHA, precision, profiles, plugins, runtime and cases",
    )
    a = p.parse_args()
    if a.compare:
        fixture = json.loads(a.fixture.read_text())
        actual = json.loads(a.compare.read_text())
        for key in ("sha256", "precision", "profiles", "plugins", "cases"):
            compare(fixture[key], actual[key])
        if not actual.get("runtime"):
            raise ValueError("Missing external runtime version")
    else:
        a.fixture.write_text(json.dumps(build(), indent=2) + "\n")


if __name__ == "__main__":
    main()
