"""Check unchanged upstream model forwards against the eager implementation."""

from pathlib import Path
from contextlib import nullcontext
import hashlib
import json
import os
import sys
import traceback
import torch
import transformers as hf
from transformers import modeling_utils  # noqa: F401
import metalport
from metalport.compiler import use_compiler
from metalport.benchmark import runtime_info

ROOT = Path(".cache/round134")
LOCK = json.loads(Path(__file__).with_name("models.json").read_text())
SHAPES = {
    "LFM2-350M": [43, 1, 1],
    "harrier-oss-v1-270m": [49],
    "embeddinggemma-300m": [519],
    "gemma-2-33M": [511, 4, 1],
    "tiny-mistral-25m": [65, 3, 1],
    "starcoder2": [29, 5, 1],
    "gpt_oss": [29, 5, 1],
    "bidirectional": [43],
}


def model(name, backend):
    if name in LOCK:
        path = ROOT / name
        cls = (
            hf.AutoModel
            if name.startswith(("harrier", "embeddinggemma"))
            else hf.AutoModelForCausalLM
        )
        return cls.from_pretrained(
            path,
            attn_implementation=backend,
            dtype=torch.float32,
            local_files_only=True,
            use_safetensors=True,
        ).eval()
    kwargs = dict(
        hidden_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=256,
        sliding_window=16,
        vocab_size=3072,
        head_dim=32,
        attn_implementation=backend,
    )
    if name == "gpt_oss":
        cfg = hf.GptOssConfig(**kwargs, num_local_experts=4, num_experts_per_tok=2)
        return hf.GptOssForCausalLM(cfg).eval()
    if name == "bidirectional":
        cfg = hf.Gemma3TextConfig(
            **kwargs,
            use_bidirectional_attention=True,
            layer_types=["sliding_attention", "full_attention"],
        )
        return hf.Gemma3TextModel(cfg).eval()
    return hf.Starcoder2ForCausalLM(hf.Starcoder2Config(**kwargs)).eval()


def run(name, compiled, weights=None):
    backend = "flash_attention_2" if compiled else "eager"
    with (
        use_compiler() if compiled else nullcontext(),
        metalport.enable("mps", root=ROOT) if compiled else nullcontext() as state,
    ):
        net = model(name, backend)
        if weights is not None:
            net.load_state_dict(weights, strict=True)
        if name not in LOCK and weights is None:
            weights = {k: v.detach().clone() for k, v in net.state_dict().items()}
        net = net.to("mps")
        cache = None
        chunks = SHAPES[name]
        seq = 0
        tensors = []
        for length in chunks:
            ids = (
                (torch.arange(seq, seq + length, device="mps") * 37 + 4)
                .remainder(2701)
                .view(1, -1)
            )
            seq += length
            mask = torch.ones(1, seq, dtype=torch.long, device="mps")
            kwargs = dict(
                input_ids=ids,
                attention_mask=mask,
                past_key_values=cache,
                use_cache=len(chunks) > 1,
            )
            if len(chunks) > 1:
                kwargs["logits_to_keep"] = min(5, length)
            output = net(**kwargs)
            cache = getattr(output, "past_key_values", None)
            if len(chunks) > 1 and cache is None:
                raise AssertionError("missing cache")
            tensors.append(
                (
                    output.logits
                    if hasattr(output, "logits")
                    else output.last_hidden_state
                )
                .float()
                .cpu()
            )
        calls = (
            {k: v for k, v in state.counts.items() if k.startswith("compiler/")}
            if compiled
            else {}
        )
        if compiled and not calls.get("compiler/hf_attention"):
            raise AssertionError("model skipped compiled attention")
        return weights, tensors, calls, sum(t.numel() for t in net.parameters())


def check(name):
    for f, h in LOCK.get(name, {}).get("files", {}).items():
        if hashlib.sha256((ROOT / name / f).read_bytes()).hexdigest() != h:
            raise ValueError("checkpoint mismatch")
    torch.manual_seed(134)
    w, refs, _, n = run(name, False)
    _, out, calls, _ = run(name, True, w)
    rows = []
    for a, b in zip(out, refs, strict=True):
        err = float((a - b).norm() / b.norm().clamp_min(1.0e-8))
        if not err < 0.0003 or not a.isfinite().all():
            raise AssertionError(f"relative L2 {err}")
        rows.append(
            dict(
                relative_l2=err,
                max_abs=(a - b).abs().max().item(),
                positions=a.size(1),
                top1=int((a.argmax(-1) == b.argmax(-1)).sum())
                if len(refs) > 1
                else None,
            )
        )
    return dict(
        parameters=n,
        source="checkpoint" if name in LOCK else "initialized",
        chunks=SHAPES[name],
        calls=calls,
        comparisons=rows,
    )


@torch.inference_mode()
def main():
    if os.getenv("PYTORCH_ENABLE_MPS_FALLBACK") != "0":
        raise ValueError("disable fallback")
    results = {}
    for name in sys.argv[2:] or SHAPES:
        try:
            results[name] = check(name)
        except Exception as exc:
            traceback.print_exc()
            results[name] = dict(error=type(exc).__name__, message=str(exc)[:200])
        print(name, results[name], flush=True)
        torch.mps.empty_cache()
    Path(sys.argv[1]).write_text(
        json.dumps(
            dict(
                runtime=runtime_info(torch),
                transformers=hf.__version__,
                results=results,
            ),
            indent=2,
        )
        + "\n"
    )
    if any("error" in v for v in results.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
