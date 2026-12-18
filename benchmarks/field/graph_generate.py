"""Compare eager generation with graph replay of each decode MLP, using the same weights."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import torch
import transformers

from metalport.benchmark import runtime_info
from metalport.graph import CUDAGraph, graph


PROMPTS = (
    "What causes the seasons on Earth? Explain in two sentences.",
    "Write a short Python function that returns the median of three integers.",
    "A bike travels 35 km in 2 hours. What is its average speed?",
    "Translate into Spanish: The red bicycle passed a quiet lake.",
    "Continue the number sequence and explain the rule. 1, 1, 2, 3, 5, 8,",
    "Suggest two easy ways to avoid wasting food at home.",
    "Why does a rainbow form when sunlight passes through raindrops?",
    "Give three test cases for a function that reverses a list.",
)
LIMITS = {torch.float32: 5e-5, torch.float16: .002, torch.bfloat16: .012}


class DecodeMLP(torch.nn.Module):
    """Benchmark-only wrapper. Other layers and prefill stay in eager PyTorch."""
    def __init__(self, layer):
        super().__init__()
        self.layer = layer
        self.g = CUDAGraph()
        self.replays = 0

    def forward(self, x):
        if x.shape[:2] != (1, 1):
            return self.layer(x)
        if not self.replays:
            self.x = torch.empty(x.shape, dtype=x.dtype, device=x.device)
            with graph(self.g):
                self.y = self.layer(self.x)
        assert self.x.shape == x.shape and self.x.dtype == x.dtype
        self.x.copy_(x)
        self.g.replay()
        self.replays += 1
        return self.y.clone()


class NonfiniteLogits(Exception):
    def __init__(self, step, count):
        super().__init__(f"Nonfinite logits at step {step}")
        self.step = step
        self.count = count


def decode(model, ids, count):
    cache = None
    tokens, logits = [], []
    for step in range(count):
        out = model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
        cache = out.past_key_values
        scores = out.logits[0, -1].float().cpu()
        finite = torch.isfinite(scores)
        if not finite.all():
            raise NonfiniteLogits(step, int((~finite).sum()))
        token = int(scores.argmax())
        tokens.append(token)
        logits.append(scores)
        ids = torch.tensor([[token]], device="mps")
    return tokens, torch.stack(logits)


def compare(model, inputs, count, dtype, promote_gelu=False, projections=False):
    # Optional control for differences between the two eager MPS GELU implementations.
    # Keep the actual replay path and all other layers unchanged.
    refs = []
    handles = []
    try:
        if promote_gelu:
            for layer in model.model.layers:
                def fp32(module, args, output):
                    x = args[0]
                    return torch.nn.functional.gelu(x.float(), approximate="tanh").to(x.dtype)
                handles.append(layer.mlp.act_fn.register_forward_hook(fp32))
        for i, ids in enumerate(inputs):
            try:
                refs.append(decode(model, ids, count))
            except NonfiniteLogits as exc:
                return dict(dtype=str(dtype), results=[], replays=0,
                            failure=dict(stage="eager", prompt=i, step=exc.step, nonfinite=exc.count))
    finally:
        for handle in handles:
            handle.remove()
    layers = model.model.layers
    if projections:
        slots = [(block.mlp, name) for block in layers
                 for name in ("gate_proj", "up_proj", "down_proj")]
    else:
        slots = [(block, "mlp") for block in layers]
    wrappers = [DecodeMLP(getattr(parent, name)) for parent, name in slots]
    rows = []
    try:
        for (parent, name), wrapper in zip(slots, wrappers):
            setattr(parent, name, wrapper)
        for i, (ids, (expected, logits)) in enumerate(zip(inputs, refs)):
            actual, scores = decode(model, ids, count)
            # Only compare logits for identical contexts, including the first divergent decision.
            common = next((j for j in range(count) if expected[j] != actual[j]), count)
            stop = min(count, common + 1)
            errs = (scores[:stop] - logits[:stop]).norm(dim=1) / logits[:stop].norm(dim=1).clamp_min(1.e-12)
            worst = float(errs.max())
            rows.append(dict(prompt=i, prefill=ids.numel(), matching_prefix=common,
                             expected=expected, actual=actual, max_relative=worst,
                             passed=common == count and worst <= LIMITS[dtype]))
            print(i, common, worst, flush=True)
        assert all(w.replays == len(inputs) * (count-1) for w in wrappers)
    finally:
        for (parent, name), wrapper in zip(slots, wrappers):
            setattr(parent, name, wrapper.layer)
            wrapper.g.reset()
    return dict(layers=len(layers), replays=sum(w.replays for w in wrappers),
                dtype=str(dtype), limit=LIMITS[dtype], results=rows)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--prompts", type=int, default=len(PROMPTS))
    parser.add_argument("--dtype", choices=("float32", "float16", "bfloat16"), default="float32")
    parser.add_argument("--promote-gelu", action="store_true",
                        help="Diagnostic only. Use FP32 tanh GELU in the eager Gemma 3 control")
    parser.add_argument("--projections", action="store_true",
                        help="Replay the three MLP projections separately, leaving activation and gating eager")
    args = parser.parse_args()
    assert __debug__ and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "0"
    assert 1 <= args.prompts <= len(PROMPTS) and 2 <= args.tokens <= 256
    torch.set_num_threads(1)
    info = runtime_info(torch)
    with (args.model / "model.safetensors").open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    dtype = getattr(torch, args.dtype)
    local = dict(local_files_only=True, trust_remote_code=False)
    tokenizer = transformers.AutoTokenizer.from_pretrained(args.model, **local)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        args.model, dtype=dtype, use_safetensors=True, attn_implementation="sdpa", **local).eval().to("mps")
    assert model.config.model_type in ("qwen2", "qwen3", "gemma3_text")
    inputs = [tokenizer(text, return_tensors="pt").input_ids.to("mps") for text in PROMPTS[:args.prompts]]
    assert all(ids.numel() > 1 for ids in inputs)
    if args.promote_gelu and (model.config.model_type != "gemma3_text"
                              or model.config.hidden_activation != "gelu_pytorch_tanh"):
        parser.error("This control requires a Gemma 3 checkpoint with tanh GELU")
    report = compare(model, inputs, args.tokens, dtype, args.promote_gelu, args.projections)
    report["projections"] = args.projections
    report["promote_gelu"] = args.promote_gelu
    assert info == runtime_info(torch)
    report.update(software=info, model=model.config.model_type, transformers=transformers.__version__,
                  weights_sha256=digest, tokens=args.tokens)
    args.dest.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if "failure" in report or not all(r["passed"] for r in report["results"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
