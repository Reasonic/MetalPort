"""Source replay against trusted TensorRT plans on the RTX host."""

import hashlib
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rtx"))
from project import MODEL, CODE, encode


def samples(n):
    for shift in (-21, 0, 19):
        yield (
            (np.arange(n * 3, dtype=np.float32).reshape(n, 3) * 7 + shift) % 31 - 15
        ) / 8


def cuda(kind, report, plans):
    import tensorrt as trt
    from engines import LOG

    plan = (Path(plans) / (kind + ".plan")).read_bytes()
    assert hashlib.sha256(plan).hexdigest() == report["sha256"]
    runtime = trt.Runtime(LOG)
    engine = runtime.deserialize_cuda_engine(plan)
    assert engine
    context = engine.create_execution_context()
    stream = torch.cuda.Stream()
    for n in range(1, 10) if kind != "static" else [4]:
        if kind != "static":
            assert context.set_input_shape("features", (n, 3))
        x = torch.zeros((n, 3), device="cuda")
        y = torch.empty((n, 2), device="cuda")
        assert context.set_tensor_address("features", x.data_ptr())
        assert context.set_tensor_address("scores", y.data_ptr())
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):

            def enqueue():
                assert context.execute_async_v3(stream.cuda_stream)

            enqueue()
            stream.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=stream):
                enqueue()
            for a in samples(n):
                x.copy_(torch.from_numpy(a))
                enqueue()
                eager = y.clone()
                y.fill_(float("nan"))
                g.replay()
                stream.synchronize()
                assert torch.equal(eager, y) and torch.isfinite(y).all()
                yield dict(n=n, source=encode(a), output=encode(y.cpu().numpy()))
            g.reset()


def metal(kind, report, folder):
    from metalport.trt_source import SourceEngine
    from metalport.runtime import Unsupported
    import onnx

    payload = MODEL
    if kind == "static":
        model = onnx.load_from_string(MODEL)
        for val in (model.graph.input[0], model.graph.output[0]):
            val.type.tensor_type.shape.dim[0].dim_value = 4
        payload = model.SerializeToString()
    path = folder / "model.onnx"
    path.write_bytes(payload)
    sources = {("metalport", "ShiftSquare", "1"): (CODE, "shift", "square")}
    engine = SourceEngine(path, report, sources=sources)
    profile = engine.capture_profile(max_cached_shapes=2)
    for n in report["rejected"]:
        try:
            engine({"features": torch.zeros((n, 3), device="mps")})
        except Unsupported:
            pass
        else:
            raise AssertionError("Accepted invalid profile")
    for n in range(1, 10) if kind != "static" else [4]:
        x = torch.zeros((n, 3), device="mps")
        bound = engine.capture({"features": x})
        for a in samples(n):
            x.copy_(torch.from_numpy(a))
            original = x.clone()
            scratch = torch.empty(n, 2, device="mps") if kind == "plugin" else None
            eager = engine({"features": x}, workspace=scratch)["scores"]
            y = bound(workspace=scratch)["scores"]
            assert torch.equal(original, x) and torch.equal(eager, y)
            # This binding uses a different allocation on each invocation.
            changed = x.clone()
            z = profile({"features": changed}, workspace=scratch)["scores"]
            assert torch.equal(changed, original) and torch.equal(z, y)
            assert profile.cached_batches[-1] == n and len(profile.cached_batches) <= 2
            yield dict(n=n, source=encode(a), output=encode(y.cpu().numpy()))
        bound.close()
        try:
            bound(workspace=scratch)
        except Unsupported:
            pass
        else:
            raise AssertionError("Released graph replayed")
    profile.close()
    assert not profile.cached_batches


@torch.inference_mode()
def main(device, destination, plans="."):
    assert device in ("cuda", "mps")
    reports = Path("evidence/field/rtx")
    if device == "cuda":
        from engines import Creator, trt, PLUGIN

        torch.cuda.init()
        creator = Creator()
        assert trt.get_plugin_registry().register_creator(creator, PLUGIN["namespace"])
    else:
        import os

        assert os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] == "0"
        oracle = json.loads(
            Path("evidence/field/two_devices/profile-cuda.json").read_text()
        )
    result = dict(torch=torch.__version__, device=device)
    with tempfile.TemporaryDirectory() as tmp:
        for kind in ("static", "dynamic", "plugin"):
            report = json.loads((reports / (kind + ".json")).read_bytes())
            data = list(
                cuda(kind, report, plans)
                if device == "cuda"
                else metal(kind, report, Path(tmp))
            )
            if device != "cuda":
                assert data == oracle[kind]
            print(kind, len(data), flush=True)
            result[kind] = data
    Path(destination).write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable checks")
    main(*sys.argv[1:])
