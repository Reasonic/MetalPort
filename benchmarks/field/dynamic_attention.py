"""Verify one symbolic graph per model across changing batches and lengths."""

import argparse
import json
import os
from pathlib import Path
import traceback

import torch
from torch.export import Dim
import transformers as hf

from metalport.benchmark import runtime_info
from metalport.graph import capture_dynamic
from metalport.runtime import session, Unsupported


class Backbone(torch.nn.Module):
    """Select tensor inputs and outputs. Leave the model and its attention code unchanged."""

    def __init__(self, model):
        super().__init__()
        self.model = model
        self.kind = model.config.model_type

    def forward(self, x, *other):
        if self.kind in ("dinov2_with_registers", "vit"):
            return self.model(pixel_values=x, return_dict=False)[0]
        if self.kind in ("whisper", "t5"):
            result = self.model(
                x, decoder_input_ids=other[0], use_cache=False, return_dict=False
            )
            return result[0], result[1]
        if self.kind in ("bloom", "gpt_neo"):
            return self.model(
                input_ids=x, attention_mask=other[0], use_cache=False, return_dict=False
            )[0]
        return self.model(input_ids=x, attention_mask=other[0], return_dict=False)[0]


def inputs(cfg):
    batch = Dim("batch", min=1, max=3)
    tokens = Dim("tokens", min=4, max=160)
    decoder = Dim("decoder", min=4, max=40)
    batches = []

    def ids(b, n):
        return torch.randint(5, 100, (b, n), device="mps")

    for b, n, d in [(2, 17, 11), (1, 4, 17), (3, 131, 4), (2, 160, 40), (2, 17, 11)]:
        if cfg.model_type in ("vit", "dinov2_with_registers"):
            side = 224 if cfg.model_type == "dinov2_with_registers" else cfg.image_size
            args = (torch.randn(b, 3, side, side, device="mps"),)
            shapes = ({0: batch},)
        elif cfg.model_type == "whisper":
            args = (
                torch.randn(
                    b, cfg.num_mel_bins, 2 * cfg.max_source_positions, device="mps"
                ),
                ids(b, d),
            )
            shapes = ({0: batch}, {0: batch, 1: decoder})
        elif cfg.model_type == "t5":
            args = (ids(b, n), ids(b, d))
            shapes = ({0: batch, 1: tokens}, {0: batch, 1: decoder})
        else:
            mask = torch.ones((b, n), device="mps", dtype=torch.long)
            mask[0, -(n // 3) :] = 0
            args = (ids(b, n), mask)
            shapes = ({0: batch, 1: tokens}, {0: batch, 1: tokens})
        batches.append(args)
    return batches, shapes


def tensors(output):
    return (output,) if isinstance(output, torch.Tensor) else output


def verify(net, batches, shapes, controls, fused, expected):
    graph = capture_dynamic(net, batches[0], shapes, fuse_attention=fused)
    assert graph.fusions == (expected if fused else 0), (graph.fusions, expected)
    errors = []
    with session("mps") as counts:
        for args, refs in zip(batches, controls, strict=True):
            results = tensors(graph.replay(*args))
            trial = []
            for value, ref in zip(results, refs, strict=True):
                assert (
                    value.is_mps
                    and value.shape == ref.shape
                    and value.dtype == ref.dtype
                )
                assert torch.isfinite(value).all()
                if not fused:
                    assert torch.equal(value, ref)
                err = float((value - ref).norm() / ref.norm().clamp_min(1e-12))
                trial.append(err)
                assert err <= 1e-4, err
            errors.append(trial)
        bad = tuple(t.repeat(2, *([1] * (t.ndim - 1))) for t in batches[0])
        try:
            graph.replay(*bad)
        except Unsupported as exc:
            assert "dimension" in str(exc)
        else:
            raise AssertionError("Accepted batch beyond declared maximum")
        calls = counts["compiler/fused_region"]
        assert calls == graph.fusions * len(batches)
        assert graph.replays == len(batches)
    return dict(
        replays=graph.replays,
        sites=graph.fusions,
        fused_calls=calls,
        rejected_invalid_batch=True,
        relative_errors=errors,
    )


def check(path, row):
    torch.manual_seed(5327)
    net = (
        Backbone(
            hf.AutoModel.from_pretrained(
                path,
                dtype=torch.float32,
                attn_implementation="eager",
                local_files_only=True,
                use_safetensors=True,
                trust_remote_code=False,
            )
        )
        .eval()
        .to("mps")
    )
    cfg = net.model.config
    batches, shapes = inputs(cfg)
    expected = cfg.num_hidden_layers
    if net.kind == "t5":
        expected = cfg.num_layers + 2 * cfg.num_decoder_layers
    if net.kind == "whisper":
        expected = cfg.encoder_layers + 2 * cfg.decoder_layers
    gold = [tensors(net(*args)) for args in batches]
    row.update(
        architecture=type(net.model).__name__,
        shapes=[[list(x.shape) for x in args] for args in batches],
    )
    row["dynamic"] = verify(net, batches, shapes, gold, False, expected)
    row["fusion"] = verify(net, batches, shapes, gold, True, expected)
    row["passed"] = True


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("models", nargs="+")
    args = parser.parse_args()
    assert __debug__ and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "0"
    torch.set_num_threads(1)
    report = dict(runtime=runtime_info(torch), transformers=hf.__version__, trials=[])
    for key in args.models:
        row = dict(key=key, passed=False)
        try:
            check(args.root / key, row)
        except Exception as exc:
            traceback.print_exc()
            row.update(error=type(exc).__name__ + " " + str(exc)[:220])
        report["trials"].append(row)
        args.dest.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(
            "RESULT",
            key,
            row["passed"],
            row.get("fusion", {}).get("fused_calls"),
            row.get("error", ""),
            flush=True,
        )
        torch.mps.empty_cache()
    if not all(t["passed"] for t in report["trials"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
