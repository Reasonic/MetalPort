"""Check seeded FP32 forward and backward on untouched pretrained Transformers models."""

import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import traceback

import torch
from metalport import training
from metalport.benchmark import runtime_info
from metalport.compiler import use_compiler
from .attention_models import attention_count, inputs, hf


def gradients(path, batch, placement, math_mode=False):
    with (
        use_compiler() if placement else nullcontext(),
        training.enable(
            root=path.resolve(), placement=placement, attention_math=math_mode
        )
        if placement
        else nullcontext() as state,
    ):
        net = (
            hf.AutoModel.from_pretrained(
                path,
                local_files_only=True,
                trust_remote_code=False,
                use_safetensors=True,
                dtype=torch.float32,
                attn_implementation="flash_attention_2" if placement else "sdpa",
            )
            .to("mps")
            .train()
        )
        torch.manual_seed(51309)
        out = net(**batch).last_hidden_state
        probe = torch.randn(out.shape).to("mps")
        (out * probe).mean().backward()
        grads = {
            name: p.grad.cpu()
            for name, p in net.named_parameters()
            if p.grad is not None
        }
        return (
            out.detach().cpu(),
            grads,
            state.counts[
                "compiler/hf_sdpa" if math_mode else "compiler/attention_autograd"
            ]
            if state
            else 0,
            state.counts["compiler/attention_dropout"] if state else 0,
        )


def compare(expected, candidate):
    x, a, _, _ = expected
    y, b, calls, dropout = candidate
    assert a.keys() == b.keys() and a
    # Aggregate all gradient elements, including biases and input embeddings.
    norm, diff = 0.0, 0.0
    for key in sorted(a):
        assert a[key].shape == b[key].shape
        for i, j in zip(a[key].flatten().split(2**20), b[key].flatten().split(2**20)):
            norm += float(i.double().square().sum())
            diff += float((i.double() - j.double()).square().sum())
    return dict(
        output_error=float((x - y).norm() / x.norm()),
        grad_error=(diff / norm) ** 0.5,
        parameters=sum(t.numel() for t in a.values()),
        gradient_tensors=len(a),
        attention_calls=calls,
        dropout_calls=dropout,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("models", nargs="+")
    p.add_argument("--modes", default="source,dynamic")
    p.add_argument("--math", action="store_true")
    a = p.parse_args()
    assert __debug__ and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "0"
    torch.set_num_threads(1)
    report = dict(runtime=runtime_info(torch), transformers=hf.__version__, trials=[])
    for name in a.models:
        path = a.root / name
        torch.manual_seed(7381)
        batch = {
            k: v.to("mps") if isinstance(v, torch.Tensor) else v
            for k, v in next(inputs(path)).items()
        }
        control = gradients(path, batch, None)
        for mode in a.modes.split(","):
            row = dict(model=name, placement=mode, passed=False, attention_math=a.math)
            try:
                row.update(compare(control, gradients(path, batch, mode, a.math)))
                assert row["attention_calls"] == attention_count(path)
                assert row["output_error"] <= 1.0e-4 and row["grad_error"] <= 5.0e-4
                row["passed"] = True
            except Exception as exc:
                traceback.print_exc()
                row["error"] = type(exc).__name__ + " " + str(exc)[:180]
            print("RESULT", row, flush=True)
            report["trials"].append(row)
            a.dest.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            torch.mps.empty_cache()
        del control
    if not all(row["passed"] for row in report["trials"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
