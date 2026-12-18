"""Check pretrained networks that request FlashAttention 2 against MPS SDPA."""

import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import traceback

import torch
import transformers as hf
from transformers import modeling_utils  # noqa: F401

import metalport
from metalport.compiler import use_compiler
from metalport.graph import capture_with_backend
from metalport.benchmark import runtime_info


def attention_count(path):
    config = hf.AutoConfig.from_pretrained(
        path, local_files_only=True, trust_remote_code=False
    )
    if config.model_type == "whisper":
        return config.encoder_layers + 2 * config.decoder_layers
    return config.num_hidden_layers


def inputs(path):
    kind = hf.AutoConfig.from_pretrained(
        path, local_files_only=True, trust_remote_code=False
    ).model_type
    if kind in ("vit", "dinov2"):
        for n in (1, 2):
            yield dict(pixel_values=torch.randn(n, 3, 224, 224))
    elif kind == "whisper":
        processor = hf.AutoFeatureExtractor.from_pretrained(path, local_files_only=True)
        for length in (5, 13):
            wave = torch.sin(torch.arange(32000) * (length * 0.033))
            feats = processor(wave.numpy(), sampling_rate=16000, return_tensors="pt")
            yield dict(
                input_features=feats.input_features,
                decoder_input_ids=torch.tensor([[50257] + list(range(1, length))]),
                use_cache=False,
            )
    else:
        tokenizer = hf.AutoTokenizer.from_pretrained(path, local_files_only=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        for n in (2, 32):
            texts = [
                "How does attention work? " * n,
                "Describe a winter morning. " * (n // 2),
            ]
            batch = tokenizer(texts, padding=True, return_tensors="pt")
            args = dict(
                input_ids=batch.input_ids, attention_mask=batch.attention_mask.bool()
            )
            if kind in ("granitemoehybrid", "gpt2", "llama", "qwen2"):
                args["use_cache"] = False
            yield args


def replay(net, batch, backend):
    def forward():
        result = net(**batch)
        if hasattr(result, "encoder_last_hidden_state"):
            return result.last_hidden_state, result.encoder_last_hidden_state
        return (result.last_hidden_state,)

    # Exercise the same executable with changed image, audio or text tensors.
    # A different static shape gets its own executable.
    gold = forward()
    g, outputs = capture_with_backend(backend, forward)
    ptrs = [x.data_ptr() for x in outputs]
    results = []
    try:
        for iteration in range(4):
            if iteration:
                for key, value in batch.items():
                    if key in ("pixel_values", "input_features"):
                        value.mul_(0.9).add_(0.01)
                    elif key in ("input_ids", "decoder_input_ids"):
                        value[:, 1].add_(1)
                    elif key == "attention_mask":
                        value[0, 1] = iteration % 2 == 0
                gold = forward()
            g.replay()
            assert [x.data_ptr() for x in outputs] == ptrs
            for x, y in zip(outputs, gold):
                err = float((x - y).norm() / y.norm().clamp_min(1.0e-12))
                assert err <= 5.0e-5
                if backend == "aten":
                    assert torch.equal(x, y)
                results.append(err)
        return len(g._capture.nodes), results
    finally:
        g.reset()


def run(path, batches, mode):
    args = dict(
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        dtype=torch.float32,
        attn_implementation="flash_attention_2" if mode else "sdpa",
    )
    with (
        use_compiler() if mode else nullcontext(),
        metalport.enable("mps", root=path.resolve(), placement=mode)
        if mode
        else nullcontext() as state,
    ):
        net = hf.AutoModel.from_pretrained(path, **args).eval().to("mps")
        outputs = []
        for batch in batches:
            result = net(**batch)
            outputs.append(result.last_hidden_state.cpu())
            if hasattr(result, "encoder_last_hidden_state"):
                outputs.append(result.encoder_last_hidden_state.cpu())
        calls = (
            {k: v for k, v in state.counts.items() if k.startswith("compiler/")}
            if mode
            else {}
        )
        return outputs, type(net).__name__, net.config._attn_implementation, calls


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("models", nargs="+")
    p.add_argument("--modes", default="source,dynamic")
    a = p.parse_args()
    assert __debug__ and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "0"
    torch.set_num_threads(1)
    report = dict(runtime=runtime_info(torch), transformers=hf.__version__, trials=[])
    for name in a.models:
        torch.manual_seed(7381)
        path = a.root / name
        refs = None
        for mode in [None, *a.modes.split(",")]:
            item = dict(model=name, placement=mode, passed=False)
            try:
                if not mode:
                    batches = [
                        {
                            k: v.to("mps") if isinstance(v, torch.Tensor) else v
                            for k, v in b.items()
                        }
                        for b in inputs(path)
                    ]
                if mode in ("graph", "aten"):
                    model = (
                        hf.AutoModel.from_pretrained(
                            path,
                            dtype=torch.float32,
                            attn_implementation="sdpa",
                            use_safetensors=True,
                            trust_remote_code=False,
                            local_files_only=True,
                        )
                        .eval()
                        .to("mps")
                    )
                    checks = [
                        replay(
                            model,
                            {
                                k: v.clone() if isinstance(v, torch.Tensor) else v
                                for k, v in b.items()
                            },
                            "mpsgraph" if mode == "graph" else "aten",
                        )
                        for b in batches
                    ]
                    item.update(
                        cls=type(model).__name__,
                        passed=True,
                        nodes=[n for n, _ in checks],
                        relative_errors=[e for _, es in checks for e in es],
                        replays=4 * len(checks),
                    )
                    del model
                else:
                    outputs, cls, backend, calls = run(path, batches, mode)
                    item.update(cls=cls, backend=backend, calls=calls)
                    if not mode:
                        refs = outputs
                        assert backend == "sdpa"
                    assert len(outputs) == len(refs) and all(
                        torch.isfinite(x).all() for x in outputs
                    )
                    item["relative_errors"] = [
                        float((x - y).norm() / y.norm().clamp_min(1e-12))
                        for x, y in zip(outputs, refs)
                    ]
                    assert max(item["relative_errors"]) <= 1e-4
                    if mode:
                        assert backend == "metalport_compiled_attention" or (
                            backend == "sdpa"
                            and calls.get("compiler/hf_sdpa")
                            == attention_count(path) * len(batches)
                        )
                        expected = attention_count(path) * len(batches)
                        assert calls.get("compiler/fx_attention", 0) == expected
                    item["passed"] = True
            except Exception as exc:
                item["passed"] = False
                traceback.print_exc()
                item["error"] = type(exc).__name__ + " " + str(exc)[:180]
            report["trials"].append(item)
            print("RESULT", item, flush=True)
            a.dest.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            torch.mps.empty_cache()
            if not mode and not item["passed"]:
                break
    if not all(row["passed"] for row in report["trials"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
