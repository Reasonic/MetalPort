"""Compare first-step intermediate tensors using two independent static caches."""

from pathlib import Path
import argparse, json
import torch
import transformers as tr
from metalport.graph import capture_with_backend
from .graph_generate import PROMPTS


class Observe(torch.overrides.TorchFunctionMode):
    """Expose floating-point arithmetic results in the first decoder blocks."""

    def __init__(self):
        super().__init__()
        self.results = []
        self.names = []

    def __torch_function__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        if (
            func.__name__
            in (
                "embedding",
                "linear",
                "layer_norm",
                "matmul",
                "bmm",
                "cos",
                "sin",
                "add",
                "sub",
                "mul",
                "neg",
                "scaled_dot_product_attention",
                "gelu",
                "silu",
                "rsqrt",
                "mean",
                "pow",
            )
            and len(self.names) < 48
            and isinstance(out, torch.Tensor)
            and out.is_floating_point()
            and out.is_mps
        ):
            self.results.append(out.contiguous().clone())
            self.names.append(func.__name__)
        return out


def run(model, tok, index, dtype):
    ids = tok(PROMPTS[index], return_tensors="pt").input_ids.to("mps")
    length = ids.size(1) - 1
    caches = [tr.StaticCache(config=model.config, max_cache_len=128) for _ in range(2)]

    def forward(cache, tokens, pos, mask):
        opts = (
            dict(cache=cache)
            if int(tr.__version__.split(".")[0]) >= 5
            else dict(past_key_values=cache, cache_position=pos)
        )
        return model(
            input_ids=tokens,
            position_ids=pos[None],
            attention_mask=mask,
            use_cache=True,
            **opts,
        ).logits

    pre = torch.zeros(1, 1, length, 128, device="mps", dtype=dtype)
    pre.masked_fill_(
        torch.ones(length, 128, device="mps", dtype=torch.bool).triu(1), -torch.inf
    )
    for cache in caches:
        forward(cache, ids[:, :-1], torch.arange(length, device="mps"), pre)
    token = ids[:, -1:].clone()
    pos = torch.tensor([length], device="mps")
    mask = torch.zeros(1, 1, 1, 128, device="mps", dtype=dtype)
    mask[..., length + 1 :] = -torch.inf

    def observed(cache, trace):
        with trace:
            out = forward(cache, token, pos, mask)
        return (*trace.results, out)

    eager, compiled = Observe(), Observe()
    want = observed(caches[0], eager)
    graph, got = capture_with_backend("mpsgraph", observed, caches[1], compiled)
    graph.replay()
    assert eager.names == compiled.names and len(eager.names) > 5
    rows = []
    for name, left, right in zip([*eager.names, "logits"], want, got, strict=True):
        ref, actual = left.cpu().double(), right.cpu().double()
        finite = bool(torch.isfinite(ref).all() and torch.isfinite(actual).all())
        rows.append(
            dict(
                op=name,
                shape=list(left.shape),
                exact=torch.equal(ref, actual),
                finite=finite,
                max_abs=float((ref - actual).abs().max()) if finite else None,
            )
        )
    graph.reset()
    return dict(index=index, ops=rows)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument(
        "--dtype", choices=("float32", "float16", "bfloat16"), default="float32"
    )
    args = p.parse_args()
    torch.set_num_threads(1)
    dtype = getattr(torch, args.dtype)
    opts = dict(local_files_only=True, trust_remote_code=False)
    tok = tr.AutoTokenizer.from_pretrained(args.source, **opts)
    m = (
        tr.AutoModelForCausalLM.from_pretrained(
            args.source,
            dtype=dtype,
            attn_implementation="sdpa",
            use_safetensors=True,
            **opts,
        )
        .eval()
        .to("mps")
    )
    rows = [
        run(m, tok, i, dtype)
        for i in ((1, 3, 5, 7) if dtype == torch.float32 else (0, 1))
    ]
    print([next((x["op"] for x in r["ops"] if not x["exact"]), None) for r in rows])
    args.dest.write_text(
        json.dumps(dict(torch=torch.__version__, dtype=args.dtype, rows=rows), indent=2)
    )


if __name__ == "__main__":
    main()
