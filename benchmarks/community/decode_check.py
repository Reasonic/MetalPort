"""Untimed native MPS single-query attention checks on actual model tensors."""

import math
import os
from pathlib import Path
from unittest.mock import patch

ISSUE = "https://github.com/Reasonic/MetalPort/issues/6"
LIMIT = 0.05


def reference(q, k, v, scale=None, mask=None):
    """Independent CPU FP64 attention, without expanding the cached keys."""
    import torch

    if (
        q.ndim != 4
        or q.size(-2) != 1
        or k.ndim != 4
        or k.shape != v.shape
        or k.size(0) != q.size(0)
        or k.size(-1) != q.size(-1)
        or q.size(1) % k.size(1)
    ):
        raise ValueError("Expected one query and compatible grouped key/value heads")
    b, h, n, d = k.shape
    a, x, y = [t.detach().cpu().double() for t in (q, k, v)]
    logits = (a.reshape(b, h, -1, d) @ x.transpose(-1, -2)) * (
        d**-0.5 if scale is None else scale
    )
    if mask is not None:
        m = mask.detach().cpu()
        scores = logits.reshape(b, q.size(1), 1, n)
        scores = (
            scores.masked_fill(~m, -math.inf)
            if m.dtype == torch.bool
            else scores + m.double()
        )
        logits = scores.reshape_as(logits)
    return (logits.softmax(-1) @ y).reshape_as(a)


class Audit:
    """Retain aggregate error and shape metadata only."""

    def __init__(self):
        self.calls = 0
        self.failures = 0
        self.worst = 0.0
        self.examples = []

    def record(self, actual, ref, kv_shape):
        if actual.shape != ref.shape:
            raise ValueError("Unexpected attention output shape")
        err = float((actual.detach().cpu().double() - ref).norm()) / max(
            float(ref.norm()), 1e-12
        )
        self.calls += 1
        if not math.isfinite(err) or err > LIMIT:
            self.failures += 1
            if len(self.examples) < 6:
                self.examples.append(
                    dict(
                        call=self.calls,
                        q=list(actual.shape),
                        k=list(kv_shape),
                        relative=err if math.isfinite(err) else None,
                    )
                )
        if math.isfinite(err):
            self.worst = max(self.worst, err)

    def summary(self):
        return dict(
            calls=self.calls,
            failures=self.failures,
            max_finite_relative=self.worst,
            examples=self.examples,
        )


def validate(result, expected):
    if (
        type(expected) is not int
        or expected < 1
        or not isinstance(result, dict)
        or type(result.get("calls")) is not int
        or result["calls"] != expected
        or type(result.get("failures")) is not int
        or result["failures"] != 0
        or type(result.get("max_finite_relative")) not in (int, float)
        or not 0 <= result["max_finite_relative"] <= LIMIT
        or result.get("examples") != []
    ):
        raise ValueError(
            f"The single-query decode check failed or incomplete. Exclude this baseline. See {ISSUE}"
        )


def probe_model(directory, chars=6000, *, use_metalport=False):
    """One text-only greedy request in a standalone process. No remote code."""
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    if (
        not torch.backends.mps.is_available()
        or os.getenv("PYTORCH_ENABLE_MPS_FALLBACK") != "0"
    ):
        raise ValueError("Requires MPS with PYTORCH_ENABLE_MPS_FALLBACK=0")
    root = Path(directory).resolve(strict=True)
    if not 1 <= chars <= 32000:
        raise ValueError("Use 1 to 32000 prompt characters")
    text = (root / "README.md").read_text(encoding="utf-8")[:chars]
    tok = AutoTokenizer.from_pretrained(
        root, local_files_only=True, trust_remote_code=False
    )
    model = AutoModelForImageTextToText.from_pretrained(
        root,
        dtype=torch.bfloat16,
        device_map={"": "mps"},
        attn_implementation="sdpa",
        use_safetensors=True,
        local_files_only=True,
        trust_remote_code=False,
    ).eval()
    messages = [
        dict(
            role="user",
            content="Summarize this model card in three sentences.\n\n" + text,
        )
    ]
    ids = tok.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
    ).to("mps")
    from contextlib import nullcontext

    context = nullcontext()
    if use_metalport:
        import metalport

        context = metalport.enable(
            "mps",
            root=Path(__file__).resolve().parent,
            placement="source",
            external_sdpa=True,
        )
    original = F.scaled_dot_product_attention
    audit = Audit()

    def checked(
        query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, **kwargs
    ):
        out = original(
            query,
            key,
            value,
            attn_mask=attn_mask,
            dropout_p=dropout_p,
            is_causal=is_causal,
            **kwargs,
        )
        if query.shape[-2] == 1:
            if (
                dropout_p
                or is_causal
                or not out.is_mps
                or query.dtype != torch.bfloat16
            ):
                raise ValueError("Expected noncausal BF16 decode without dropout")
            audit.record(
                out,
                reference(query, key, value, kwargs.get("scale"), attn_mask),
                key.shape,
            )
        return out

    with (
        torch.inference_mode(),
        # This audit certifies the Metal kernel, even on builds with native GQA.
        patch.dict(os.environ, METALPORT_AUTOTUNE="0") if use_metalport else nullcontext(),
        context as state,
        patch.object(F, "scaled_dot_product_attention", checked),
    ):
        tokens = model.generate(
            **ids,
            max_new_tokens=16,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
        )
    prompt = ids["input_ids"].shape[-1]
    count = tokens.shape[-1] - prompt
    expected = (count - 1) * model.config.text_config.num_hidden_layers
    return dict(
        chip=torch.backends.mps.get_name(),
        implementation="metalport" if use_metalport else "native",
        routes=dict(state.counts) if state is not None else {},
        token_ids=tokens[0, prompt:].tolist(),
        torch=str(torch.__version__),
        prompt_tokens=prompt,
        generated=count,
        expected=expected,
        **audit.summary(),
    )
