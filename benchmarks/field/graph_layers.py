"""Capture unmodified Transformers MLP modules and replay changing hidden states."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import torch
import transformers
from safetensors import safe_open

from metalport.benchmark import runtime_info
from metalport.graph import CUDAGraph, graph


def model_class(kind):
    if kind == "qwen2":
        from transformers.models.qwen2.modeling_qwen2 import Qwen2MLP
        return Qwen2MLP
    if kind == "qwen3":
        from transformers.models.qwen3.modeling_qwen3 import Qwen3MLP
        return Qwen3MLP
    if kind == "llama":
        from transformers.models.llama.modeling_llama import LlamaMLP
        return LlamaMLP
    if kind == "gpt_neox":
        from transformers.models.gpt_neox.modeling_gpt_neox import GPTNeoXMLP
        return GPTNeoXMLP
    if kind == "gemma3_text":
        from transformers.models.gemma3.modeling_gemma3 import Gemma3MLP
        return Gemma3MLP
    raise ValueError(f"No graph layer benchmark for {kind}")


def prepare_inputs(f, cfg, embeddings, prefix):
    width = (cfg.hidden_size,)
    if cfg.model_type == "gpt_neox":
        norm = prefix + "post_attention_layernorm."
        return torch.nn.functional.layer_norm(
            embeddings, width, f.get_tensor(norm + "weight").float(),
            f.get_tensor(norm + "bias").float(), cfg.layer_norm_eps)
    if cfg.model_type == "gemma3_text":
        norm = f.get_tensor(prefix + "pre_feedforward_layernorm.weight").float() + 1
        embeddings = embeddings * cfg.hidden_size ** .5
    else:
        norm = f.get_tensor(prefix + "post_attention_layernorm.weight").float()
    return torch.nn.functional.rms_norm(embeddings, width, norm, cfg.rms_norm_eps)


def model_inputs(folder, cfg):
    """Record the inputs that each original MLP actually receives during CPU inference."""
    if cfg.model_type not in ("qwen2", "qwen3"):
        raise ValueError("Recorded inputs require a local Qwen2 or Qwen3 checkpoint")
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        folder, local_files_only=True, trust_remote_code=False)
    text = "\n".join(
        f"Observation {i}. At {i+2} minutes we measured {i*i+3} items. "
        f"Explain whether the change since observation {i-1} was expected."
        for i in range(1, 32))
    tokens = tokenizer(text, return_tensors="pt").input_ids[:, :512].contiguous()
    model = transformers.AutoModel.from_pretrained(
        folder, local_files_only=True, trust_remote_code=False, use_safetensors=True,
        dtype=torch.float32, attn_implementation="eager").eval()
    samples = {}
    def hook(index):
        def record(module, args):
            assert index not in samples and len(args) == 1
            samples[index] = args[0][0].detach().clone()
        return record
    handles = [layer.mlp.register_forward_pre_hook(hook(i)) for i, layer in enumerate(model.layers)]
    try:
        model(input_ids=tokens, use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
    assert len(samples) == cfg.num_hidden_layers
    return samples, dict(tokens=tokens.numel(), token_sha256=hashlib.sha256(tokens.numpy().tobytes()).hexdigest())


def verify(layer, samples, rows, count):
    x = torch.empty((1, rows, samples.size(1)), device="mps", dtype=samples.dtype)
    state = torch.zeros_like(x)
    g = CUDAGraph()
    calls = []
    hook = layer.register_forward_hook(lambda *args: calls.append(1))
    with graph(g):
        branch = layer(x)
        output = branch + state
        state.copy_(x)
    hook.remove()
    assert calls == [1] and state.count_nonzero().item() == 0
    pointers = [t.data_ptr() for t in (x, state, branch, output)]
    worst = 0.0
    invalid = []
    expected = torch.zeros_like(x)
    for i in range(count):
        pos = (i * 37) % (len(samples) - rows + 1)
        x.copy_(samples[pos:pos + rows].unsqueeze(0))
        g.replay()
        assert pointers == [t.data_ptr() for t in (x, state, branch, output)]
        assert torch.equal(state, x)
        ref = layer(x)
        for tensor, target in ((branch, ref), (output, ref + expected)):
            a, b = tensor.float().cpu(), target.float().cpu()
            if not (torch.isfinite(a).all() and torch.isfinite(b).all()):
                invalid.append(dict(index=i, position=pos, replay=int((~a.isfinite()).sum()),
                                    eager=int((~b.isfinite()).sum())))
                break
            error = ((a-b).norm() / b.norm().clamp_min(1e-12)).item()
            worst = max(worst, error)
        expected.copy_(x)
    g.reset()
    limit = {torch.bfloat16: .012, torch.float16: .002, torch.float32: .00005}[samples.dtype]
    return dict(rows=rows, dtype=str(samples.dtype), replays=count, max_relative=worst,
                limit=limit, passed=not invalid and worst <= limit, addresses_stable=True,
                state_exact=True, nonfinite_replays=len(invalid), first_nonfinite=invalid[:1])


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("models", type=Path, nargs="+")
    p.add_argument("--count", type=int, default=32)
    p.add_argument("--layers", type=int, help="Limit the number of layers")
    p.add_argument("--start-layer", type=int, default=0)
    p.add_argument("--recorded", action="store_true", help="Record Qwen inputs during a CPU forward pass")
    p.add_argument("--rows", type=int, nargs="+", default=[1, 17, 128])
    a = p.parse_args()
    assert __debug__ and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "0"
    assert a.count > 0 and all(1 <= n <= 8192 for n in a.rows)
    assert a.layers is None or a.layers > 0
    torch.set_num_threads(1)
    info = runtime_info(torch)
    reports = []
    for folder in a.models:
        path = folder / "model.safetensors"
        cfg = transformers.AutoConfig.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
        cls = model_class(cfg.model_type)
        trials = []
        with path.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        recorded, source = (model_inputs(folder, cfg) if a.recorded else
                            (None, dict(synthetic=True)))
        if not 0 <= a.start_layer < cfg.num_hidden_layers:
            raise ValueError("Invalid starting layer")
        with safe_open(path, framework="pt") as f:
            neox = cfg.model_type == "gpt_neox"
            key = "gpt_neox.embed_in.weight" if neox else "model.embed_tokens.weight"
            embeddings = f.get_tensor(key)[:8192].float()
            if max(a.rows) > len(embeddings):
                raise ValueError("Model vocabulary is smaller than the requested sample")
            indices = range(a.start_layer, cfg.num_hidden_layers)[:a.layers]
            for i in indices:
                prefix = f"gpt_neox.layers.{i}." if neox else f"model.layers.{i}."
                values = recorded[i] if recorded is not None else prepare_inputs(f, cfg, embeddings, prefix)
                if max(a.rows) > len(values):
                    raise ValueError("Too many rows requested for this input source")
                with torch.device("meta"):
                    layer = cls(cfg).eval()
                weights = {k: f.get_tensor(prefix + "mlp." + k) for k in layer.state_dict()}
                for dtype in (torch.float32, torch.float16, torch.bfloat16):
                    layer.load_state_dict({k: v.to(device="mps", dtype=dtype) for k, v in weights.items()},
                                          strict=True, assign=True)
                    samples = values.to(dtype)
                    for n in a.rows:
                        result = verify(layer, samples, n, a.count)
                        trials.append(dict(layer=i, **result))
                print(cfg.model_type, i, len(trials), sum(not r["passed"] for r in trials), flush=True)
        reports.append(dict(model=cfg.model_type, weights_sha256=digest,
                            layers=len(indices), inputs=source, results=trials))
    assert info == runtime_info(torch)
    a.dest.write_text(json.dumps(dict(software=info, transformers=transformers.__version__,
                                      reports=reports), indent=2, allow_nan=False) + "\n")
    if any(not r["passed"] for m in reports for r in m["results"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
