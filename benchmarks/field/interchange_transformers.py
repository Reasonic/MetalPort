"""Compare pretrained vision, audio and text encoders on CPU, ONNX Runtime and MPS."""

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import tempfile

import onnxruntime as ort
import torch
import transformers as tr

from metalport.benchmark import runtime_info
from metalport.onnx_graph import ONNXGraph
from .interchange import check

GROUPS = {
    "routing": ("routed", ("vit",)),
    "visible": ("visible", ("swin", "regs")),
    "transfer": ("replay", ("dino", "vision", "image", "vit384", "dino2", "registers")),
}
AUDIO = {"transfer": ("replay", ("audio", "sound", "wi", "whsmall"))}
TEXT = {
    "routing": ("routed", ("minilm", "tiny", "e5", "multilingual")),
    "transfer": ("replay", ("distil", "bert", "albert")),
}
EXTRA_TEXT = {
    "transfer": ("replay", ("distilro", "roberta", "bge", "xlm")),
    "visible": ("visible", ("distil", "tiny", "fr")),
    "routing": ("routed", ("arctic", "gte")),
}


class FirstOutput(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, pixels):
        return self.model(pixels, return_dict=False)[0]


def _resize_aa(g, x, size, align, scales=None):
    """Opset 18 encoding of size-based, half-pixel bicubic AA in this exporter."""
    from torch.onnx import symbolic_helper as sym

    check(
        not sym._parse_arg(align, "b") and (scales is None or sym._is_none(scales)),
        "Expected size-based bicubic antialiasing with align_corners=False",
    )
    return g.op(
        "Resize",
        x,
        sym._optional_input_placeholder_tensor(g),
        sym._optional_input_placeholder_tensor(g),
        size,
        axes_i=[2, 3],
        mode_s="cubic",
        coordinate_transformation_mode_s="half_pixel",
        cubic_coeff_a_f=-0.5,
        exclude_outside_i=1,
        antialias_i=1,
    )


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def compare(actual, reference):
    check(
        actual.shape == reference.shape
        and actual.dtype == reference.dtype == torch.float32,
        "Unexpected tensor shape or dtype",
    )
    check(
        torch.isfinite(actual).all() and torch.isfinite(reference).all(),
        "Nonfinite output",
    )
    delta = actual - reference
    rel = float(delta.norm() / reference.norm().clamp_min(1e-8))
    # Class rankings are only meaningful for models with classifier heads.
    top5 = (
        torch.equal(actual.topk(5).indices, reference.topk(5).indices)
        if actual.ndim == 2
        else None
    )
    return dict(
        relative=rel,
        max_abs=float(delta.abs().max()),
        top5=top5,
        passed=rel < 5e-5 and top5 is not False,
    )


@torch.no_grad()
def run(name, spec, root, seed, path, batches):
    weights = digest(root / "model.safetensors")
    config = digest(root / "config.json")
    check(
        weights == spec["weights_sha256"]
        and config == spec.get("config_sha256", config),
        "Checkpoint mismatch",
    )
    cfg = tr.AutoConfig.from_pretrained(root, local_files_only=True)
    classes = {
        cls.__name__: cls
        for cls in (
            tr.ViTModel,
            tr.ViTForImageClassification,
            tr.Dinov2Model,
            tr.SwinForImageClassification,
            tr.Dinov2WithRegistersModel,
        )
    }
    audio = cfg.model_type == "whisper"
    text = cfg.model_type in (
        "bert",
        "distilbert",
        "albert",
        "roberta",
        "xlm-roberta",
        "camembert",
    )
    cls = (
        tr.AutoModel
        if text
        else tr.WhisperModel
        if audio
        else classes[cfg.architectures[0]]
    )
    # The portable graph contract is FP32. Some embedding repositories
    # request FP16 loading and omit the unused pooler entirely.
    options = (
        {"add_pooling_layer": False} if text and cfg.model_type != "distilbert" else {}
    )
    loaded = cls.from_pretrained(
        root,
        local_files_only=True,
        attn_implementation="eager",
        use_safetensors=True,
        dtype=torch.float32,
        **options,
    )
    model = FirstOutput(loaded.get_encoder() if audio else loaded).eval()
    del loaded
    aa = cfg.model_type == "dinov2_with_registers"
    # Force actual resampling of the pretrained 37x37 grid.
    if text:
        size = (17,)
        shape, input_name = size, "tokens"
    elif audio:
        size = (cfg.num_mel_bins, 2 * cfg.max_source_positions)
        shape, input_name = size, "features"
    else:
        size = (224, 280) if aa else (cfg.image_size, cfg.image_size)
        shape, input_name = (3, *size), "pixels"
    opset = 18 if aa else 17
    op = "aten::_upsample_bicubic2d_aa"
    # Registration is process-wide. Use only in this standalone exporter.
    if aa:
        torch.onnx.register_custom_op_symbolic(op, _resize_aa, opset)
    try:
        axes = {0: "batch", 1: "sequence"} if text else {0: "batch"}
        torch.onnx.export(
            model,
            (
                torch.full((1, *shape), 21, dtype=torch.long)
                if text
                else torch.zeros(1, *shape),
            ),
            str(path),
            input_names=[input_name],
            output_names=["scores"],
            dynamic_axes={input_name: axes, "scores": dict(axes)},
            opset_version=opset,
            dynamo=False,
        )
    finally:
        if aa:
            torch.onnx.unregister_custom_op_symbolic(op, opset)
    gen = torch.Generator().manual_seed(seed)
    controls = []
    for batch in batches:
        if text:
            length = (5, 31, 129, 255)[batch - 1]
            x = torch.randint(10, cfg.vocab_size, (batch, length), generator=gen)
        else:
            x = torch.randn(batch, *shape, generator=gen)
        controls.append((x, model(x)))
    del model
    gc.collect()
    opts = ort.SessionOptions()
    opts.inter_op_num_threads = opts.intra_op_num_threads = 1
    cpu = ort.InferenceSession(
        str(path), sess_options=opts, providers=["CPUExecutionProvider"]
    )
    refs = [
        torch.from_numpy(cpu.run(None, {input_name: x.numpy()})[0]) for x, _ in controls
    ]
    del cpu
    graph = ONNXGraph(path)
    row = dict(
        model=spec["model"],
        key=name,
        weights=weights,
        config=config,
        onnx=digest(path),
        opset=opset,
        steps=len(graph.steps),
        runs=[],
    )
    row["export_length" if text else "mel_shape" if audio else "image_size"] = size
    for (x, ref), onnx_ref in zip(controls, refs, strict=True):
        mps = graph(x.to("mps")).cpu()
        row["runs"].append(
            dict(
                batch=len(x),
                shape=list(mps.shape),
                eager=compare(mps, ref),
                ort=compare(mps, onnx_ref),
            )
        )
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--cache", type=Path, default=Path(".cache"))
    parser.add_argument("--seed", type=int, default=771954)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--audio",
        action="store_true",
        help="Check pretrained Whisper encoders on seeded mel features",
    )
    modes.add_argument(
        "--text",
        action="store_true",
        help="Check pretrained text encoders on variable token lengths",
    )
    modes.add_argument(
        "--extra-text",
        action="store_true",
        help="Check additional English and multilingual checkpoints",
    )
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 2, 3])
    args = parser.parse_args()
    check(os.getenv("PYTORCH_ENABLE_MPS_FALLBACK") == "0", "Disable fallback")
    check(all(1 <= n <= 4 for n in args.batches), "Use batch sizes between 1 and 4")
    torch.set_num_threads(1)
    data = dict(
        software=runtime_info(torch),
        transformers=tr.__version__,
        onnxruntime=ort.__version__,
        seed=args.seed,
        implicit_fallback=False,
        rows=[],
    )
    groups = GROUPS
    if args.text:
        groups = TEXT
    elif args.extra_text:
        groups = EXTRA_TEXT
    elif args.audio:
        groups = AUDIO
    for lock, (folder, names) in groups.items():
        specs = json.loads(Path(__file__).with_name(lock + "-lock.json").read_bytes())
        for name in names:
            with tempfile.TemporaryDirectory() as tmp:
                result = run(
                    name,
                    specs[name],
                    args.cache / folder / name,
                    args.seed,
                    Path(tmp) / "model.onnx",
                    args.batches,
                )
                data["rows"].append(result)
                args.out.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
                print(name, [r["ort"]["relative"] for r in result["runs"]], flush=True)
            gc.collect()
            torch.mps.empty_cache()
    check(
        all(
            run[key]["passed"]
            for row in data["rows"]
            for run in row["runs"]
            for key in ("eager", "ort")
        ),
        "Transformer comparison failed",
    )


if __name__ == "__main__":
    main()
