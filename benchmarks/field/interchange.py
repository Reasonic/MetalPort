"""Export trusted classifiers, optionally collect NVIDIA results, then check on MPS."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch


def digest(data):
    return hashlib.sha256(data).hexdigest()


def check(ok, message):
    if not ok:
        raise ValueError(message)


def export_graphs(root, cache):
    import torchvision.models as models
    from .portfolio_models import MODELS

    root.mkdir(parents=True, exist_ok=False)
    manifest = {"graphs": {}, "inputs": {}}
    for name in MODELS:
        weights = cache / Path(models.get_model_weights(name).DEFAULT.url).name
        sha = digest(weights.read_bytes())
        check(sha.startswith(weights.stem.rsplit("-", 1)[-1]), "Wrong checkpoint")
        net = models.get_model(name, weights=None).eval()
        net.load_state_dict(torch.load(weights, weights_only=True, map_location="cpu"))
        path = root / (name + ".onnx")
        torch.onnx.export(
            net,
            torch.zeros(1, 3, 224, 224),
            str(path),
            opset_version=17,
            dynamo=False,
            input_names=["images"],
            output_names=["logits"],
            dynamic_axes={"images": {0: "batch"}, "logits": {0: "batch"}},
        )
        manifest["graphs"][name] = {"weights": sha, "onnx": digest(path.read_bytes())}
    for b in (1, 2, 3):
        images = torch.randn(
            (b, 3, 224, 224), generator=torch.Generator().manual_seed(88921 + b)
        )
        path = root / f"images-{b}.npy"
        np.save(path, images.numpy(), allow_pickle=False)
        manifest["inputs"][str(b)] = digest(path.read_bytes())
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def read_bundle(root):
    from .portfolio_models import MODELS

    data = json.loads((root / "manifest.json").read_bytes())
    check(set(data["graphs"]) == set(MODELS), "Unexpected classifier set")
    check(set(data["inputs"]) == {"1", "2", "3"}, "Incomplete input set")
    inputs = {}
    for b in (1, 2, 3):
        path = root / f"images-{b}.npy"
        check(
            digest(path.read_bytes()) == data["inputs"][str(b)], "Input hash mismatch"
        )
        x = np.load(path, allow_pickle=False)
        check(
            x.shape == (b, 3, 224, 224)
            and x.dtype == np.float32
            and np.isfinite(x).all(),
            "Invalid input array",
        )
        inputs[b] = torch.from_numpy(x)
    for name, hashes in data["graphs"].items():
        check(
            digest((root / (name + ".onnx")).read_bytes()) == hashes["onnx"],
            "Graph hash mismatch",
        )
    return data, inputs


def collect(root, dest):
    """Build and deserialize only plans generated locally in this process."""
    import tensorrt as trt

    manifest, inputs = read_bundle(root)
    check(torch.cuda.is_available(), "Requires a CUDA device")
    dest.mkdir(parents=True, exist_ok=False)
    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    stream = torch.cuda.current_stream()
    report = dict(
        manifest=manifest,
        tensorrt=trt.__version__,
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(),
        engines={},
    )
    for name in manifest["graphs"]:
        builder = trt.Builder(logger)
        network = builder.create_network(0)
        parser = trt.OnnxParser(network, logger)
        if not parser.parse((root / (name + ".onnx")).read_bytes()):
            raise ValueError(
                [str(parser.get_error(i)) for i in range(parser.num_errors)]
            )
        config = builder.create_builder_config()
        if hasattr(trt.BuilderFlag, "TF32"):
            config.clear_flag(trt.BuilderFlag.TF32)
        profile = builder.create_optimization_profile()
        profile.set_shape("images", *(tuple(x.shape) for x in inputs.values()))
        check(
            config.add_optimization_profile(profile) >= 0,
            "Cannot install input profile",
        )
        serialized = builder.build_serialized_network(network, config)
        check(serialized is not None, "TensorRT build failed")
        plan = bytes(serialized)
        engine = runtime.deserialize_cuda_engine(plan)
        check(
            engine is not None and engine.num_io_tensors == 2, "Invalid TensorRT engine"
        )
        check(
            engine.get_tensor_mode("images") == trt.TensorIOMode.INPUT
            and engine.get_tensor_mode("logits") == trt.TensorIOMode.OUTPUT
            and all(
                engine.get_tensor_dtype(k) == trt.float32
                and engine.get_tensor_format(k) == trt.TensorFormat.LINEAR
                and engine.get_tensor_location(k) == trt.TensorLocation.DEVICE
                for k in ("images", "logits")
            ),
            "Expected linear FP32 TensorRT I/O",
        )
        ctx = engine.create_execution_context()
        record = report["engines"][name] = {"plan_sha256": digest(plan), "outputs": {}}
        for b, data in inputs.items():
            x = data.to("cuda").contiguous()
            check(
                ctx.set_input_shape("images", tuple(x.shape)), "Batch outside profile"
            )
            check(
                tuple(ctx.get_tensor_shape("logits")) == (b, 1000),
                "Unexpected output shape",
            )
            y = torch.empty((b, 1000), device="cuda", dtype=torch.float32)
            check(ctx.set_tensor_address("images", x.data_ptr()), "Cannot bind input")
            check(ctx.set_tensor_address("logits", y.data_ptr()), "Cannot bind output")
            check(ctx.execute_async_v3(stream.cuda_stream), "Engine execution failed")
            stream.synchronize()
            check(y.isfinite().all().item(), "Non-finite TensorRT result")
            path = dest / f"{name}-{b}.npy"
            np.save(path, y.cpu().numpy(), allow_pickle=False)
            record["outputs"][str(b)] = digest(path.read_bytes())
        del ctx, engine, serialized, parser, network, config, builder
    (dest / "references.json").write_text(json.dumps(report, indent=2) + "\n")


def compare(actual, reference):
    check(
        actual.shape == reference.shape
        and actual.dtype == reference.dtype == torch.float32,
        "Unexpected logits",
    )
    check(
        torch.isfinite(actual).all() and torch.isfinite(reference).all(),
        "Non-finite logits",
    )
    error = float((actual - reference).norm() / reference.norm().clamp_min(1e-8))
    top5 = torch.equal(actual.topk(5).indices, reference.topk(5).indices)
    return dict(
        relative=error,
        max_abs=float((actual - reference).abs().max()),
        top5=top5,
        passed=top5 and error < 5e-5,
    )


def verify(root, out, references):
    import onnxruntime as ort
    from metalport.benchmark import runtime_info
    from metalport.onnx_graph import ONNXGraph

    check(
        torch.backends.mps.is_available()
        and os.getenv("PYTORCH_ENABLE_MPS_FALLBACK") == "0",
        "Requires MPS with implicit fallback disabled",
    )
    manifest, inputs = read_bundle(root)
    report = dict(
        software=runtime_info(torch),
        onnxruntime=ort.__version__,
        manifest=manifest,
        tensorrt=None,
        implicit_fallback=False,
        rows=[],
    )
    if references is not None:
        trt = json.loads((references / "references.json").read_bytes())
        check(trt["manifest"] == manifest, "TensorRT graph or input mismatch")
        check(
            set(trt["engines"]) == set(manifest["graphs"]),
            "Incomplete TensorRT references",
        )
        report["tensorrt"] = trt
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    for name in manifest["graphs"]:
        path = root / (name + ".onnx")
        graph = ONNXGraph(path)
        cpu = ort.InferenceSession(
            str(path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        for b, x in inputs.items():
            expected = torch.from_numpy(cpu.run(["logits"], {"images": x.numpy()})[0])
            got = graph(x.to("mps")).cpu()
            row = dict(model=name, batch=b, onnx=compare(got, expected))
            if references is not None:
                path = references / f"{name}-{b}.npy"
                check(
                    digest(path.read_bytes())
                    == trt["engines"][name]["outputs"][str(b)],
                    "TensorRT reference hash mismatch",
                )
                row["trt"] = compare(
                    got, torch.from_numpy(np.load(path, allow_pickle=False))
                )
            report["rows"].append(row)
        print(name, len(report["rows"]), flush=True)
    out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    check(
        all(
            row[key]["passed"]
            for row in report["rows"]
            for key in ("onnx", "trt")
            if key in row
        ),
        "Logit or ranking comparison failed",
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_subparsers(dest="mode", required=True)
    export = modes.add_parser("export")
    export.add_argument("bundle", type=Path)
    export.add_argument("--cache", type=Path, default=Path(".cache/portfolio/weights"))
    for mode in ("collect", "verify"):
        target = modes.add_parser(mode)
        target.add_argument("bundle", type=Path)
        target.add_argument("dest", type=Path)
        if mode == "verify":
            target.add_argument("--references", type=Path)
    args = cli.parse_args()
    torch.set_num_threads(1)
    if args.mode == "export":
        export_graphs(args.bundle, args.cache)
    elif args.mode == "collect":
        collect(args.bundle, args.dest)
    else:
        verify(args.bundle, args.dest, args.references)


if __name__ == "__main__":
    main()
