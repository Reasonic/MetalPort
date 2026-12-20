"""Compare trusted pretrained video and image exports to two CPU references."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile

import onnx
import onnxruntime as ort
import torch
import torchvision
from torchvision import models
from metalport.benchmark import runtime_info
from metalport.onnx_graph import ONNXGraph

from .vision_models import DIGESTS, SHAPES, SEGMENTATION


class MainOutput(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return self.net(x)["out"]


def load(name, cache):
    weights = models.get_model_weights(name).DEFAULT
    file = Path(weights.url).name
    path = cache / file
    assert sha256(path.read_bytes()).hexdigest() == DIGESTS[name]
    flags = {}
    if name in SEGMENTATION:
        flags["weights_backbone"] = None
    old = torch.hub.get_dir()
    with tempfile.TemporaryDirectory() as tmp:
        try:
            torch.hub.set_dir(tmp)
            folder = Path(tmp) / "checkpoints"
            folder.mkdir()
            (folder / file).symlink_to(path.resolve())
            net = models.get_model(name, weights=weights, **flags)
        finally:
            torch.hub.set_dir(old)
    if name in SEGMENTATION:
        net = MainOutput(net)
    return net.eval()


@torch.inference_mode()
def export(name, net, path):
    shape = SHAPES.get(name, (3, 160, 160))
    torch.onnx.export(
        net,
        torch.zeros(1, *shape),
        str(path),
        dynamo=False,
        opset_version=17,
        input_names=["sample"],
        output_names=["logits"],
        dynamic_axes={"sample": {0: "batch"}, "logits": {0: "batch"}},
    )


def compare(candidate, ref):
    assert candidate.shape == ref.shape
    delta = (candidate - ref).double()
    relative = (delta.norm() / ref.double().norm().clamp_min(1e-30)).item()
    mismatches = int((candidate.argmax(1) != ref.argmax(1)).sum())
    assert relative < 1e-4 and (candidate.ndim > 2 or mismatches == 0), (
        relative,
        mismatches,
    )
    assert mismatches <= candidate.numel() / candidate.size(1) * 0.001, (
        relative,
        mismatches,
    )
    return relative, mismatches


@torch.inference_mode()
def measure(name, net, path, count, seed):
    graph = ONNXGraph(path)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    cpu = ort.InferenceSession(
        str(path), sess_options=opts, providers=["CPUExecutionProvider"]
    )
    gen = torch.Generator().manual_seed(seed)
    shape = SHAPES.get(name, (3, 160, 160))
    rows = []
    for i in range(count):
        x = torch.randn(1 + i % 2, *shape, generator=gen)
        eager = net(x)
        ref = torch.from_numpy(cpu.run(None, {"sample": x.numpy()})[0])
        data = x.to("mps")
        actual = graph(data)
        assert actual.is_mps and torch.equal(data.cpu(), x)
        score = actual.cpu()
        row = dict(
            batch=len(x),
            values=ref.numel(),
            decisions=ref.numel() // ref.shape[1],
            ort_eager=compare(ref, eager),
            metal_ort=compare(score, ref),
            metal_eager=compare(score, eager),
        )
        rows.append(row)
        if i % 16 == 15:
            print(name, len(rows), row["metal_ort"], flush=True)
    return dict(
        name=name,
        weights=DIGESTS[name],
        graph=sha256(path.read_bytes()).hexdigest(),
        shape=shape,
        trials=rows,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("names", nargs="*", default=list(DIGESTS))
    p.add_argument("--export", action="store_true")
    p.add_argument("--seed", type=int, default=20584122)
    p.add_argument("--count", type=int, default=4)
    a = p.parse_args()
    if (
        not __debug__
        or a.count < 1
        or not a.export
        and os.getenv("PYTORCH_ENABLE_MPS_FALLBACK") != "0"
    ):
        p.error("Enable assertions, disable fallback and choose a positive count")
    torch.set_num_threads(1)
    a.folder.mkdir(exist_ok=True, parents=True)
    info = runtime_info(torch)
    for name in a.names:
        print(name, flush=True)
        net = load(name, a.cache)
        path = a.cache / (name + ".onnx")
        if a.export:
            export(name, net, path)
            from metalport.onnx_graph import _ATTRIBUTES

            print(
                "export",
                name,
                sorted(
                    {n.op_type for n in onnx.load(path).graph.node} - set(_ATTRIBUTES)
                ),
                flush=True,
            )
        else:
            row = measure(name, net, path, a.count, a.seed + list(DIGESTS).index(name))
            assert runtime_info(torch) == info
            result = dict(
                software=info,
                ort=ort.__version__,
                vision=torchvision.__version__,
                implicit_fallback=False,
                seed=a.seed + list(DIGESTS).index(name),
                row=row,
            )
            (a.folder / (name + ".json")).write_text(json.dumps(result) + "\n")
            print("pass", name, flush=True)
            torch.mps.empty_cache()
        del net


if __name__ == "__main__":
    main()
