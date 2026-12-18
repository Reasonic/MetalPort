"""Compare learned position-table gradients against original Swin and T5 layers."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import traceback

import torch
import transformers as tr

from metalport.benchmark import runtime_info
from metalport.compiler.attention import compile_attention
from metalport.runtime import session

LOCK = json.loads(Path(__file__).with_name("score-lock.json").read_text())
MODERN = int(tr.__version__.split(".")[0]) >= 5


class Bias(torch.nn.Module):
    def __init__(self, table, indices):
        super().__init__()
        self.table = table
        self.register_buffer("indices", indices)

    def forward(self, s, b, h, i, j):
        return s + self.table[self.indices[i, j], h]


def layer_inputs(layer, n):
    if hasattr(layer, "relative_attention_bias"):
        index = torch.arange(n, device="mps")
        ids = layer._relative_position_bucket(
            index[None, :] - index[:, None],
            bidirectional=True,
            num_buckets=layer.relative_attention_num_buckets,
            max_distance=layer.relative_attention_max_distance,
        )
        kwargs = {} if MODERN else {"cache_position": index}
        return (
            Bias(layer.relative_attention_bias.weight, ids),
            [layer.q, layer.k, layer.v],
            layer.o,
            1.0,
            kwargs,
        )
    source = layer.relative_position_bias if MODERN else layer
    ids = source.relative_position_index.reshape(n, n)
    qkv = (
        [layer.q_proj, layer.k_proj, layer.v_proj]
        if MODERN
        else [layer.query, layer.key, layer.value]
    )
    head = qkv[0].out_features // layer.num_attention_heads
    return (
        Bias(source.relative_position_bias_table, ids),
        qkv,
        layer.o_proj if MODERN else None,
        head**-0.5,
        {},
    )


def compare(layer, b, n, peak):
    bias, qkv, proj, scale, kwargs = layer_inputs(layer, n)
    h = bias.table.size(1)
    x = torch.randn(b, n, qkv[0].in_features, device="mps", requires_grad=True)
    variables = [x, bias.table, *(f.weight for f in qkv)]
    expected = layer(x, **kwargs)[0]
    dy = torch.randn_like(expected)
    if peak:
        # Extend the original loss with a rowwise maximum from the same
        # projections. Re-evaluate QK independently of the compiled operator.
        u, w = [f(x).reshape(b, n, h, -1).transpose(1, 2) for f in qkv[:2]]
        logits = (u @ w.mT) * scale + bias.table[bias.indices].permute(2, 0, 1)
        peak_ref = logits.amax(-1)
        upstream = torch.randn_like(peak_ref)
        ref = torch.autograd.grad((expected, peak_ref), variables, (dy, upstream))
    else:
        ref = torch.autograd.grad(expected, variables, dy)
    assert ref[1].abs().max().item() > 0
    with (
        torch.autograd.grad_mode.set_multithreading_enabled(False),
        session("mps", _training=True) as counts,
    ):
        q, k, v = [f(x).reshape(b, n, h, -1).transpose(1, 2) for f in qkv]
        result = compile_attention(bias)(q, k, v, scale=scale, aux=peak)
        out = (result[0] if peak else result).transpose(1, 2).reshape(b, n, -1)
        actual = proj(out) if proj is not None else out
        if peak:
            maxima = result[1][..., 1]
            torch.testing.assert_close(maxima, peak_ref, atol=5e-5, rtol=5e-5)
            got = torch.autograd.grad((actual, maxima), variables, (dy, upstream))
            assert counts["compiler/attention_peak_backward"] == 1
        else:
            got = torch.autograd.grad(actual, variables, dy)
        assert counts["compiler/attention_autograd"] == 1
    errors = []
    for a, e in zip([actual, *got], [expected, *ref], strict=True):
        assert a.shape == e.shape and a.is_mps and e.is_mps
        delta = (a - e).detach()
        rel = (delta.norm() / e.detach().norm().clamp_min(1e-7)).item()
        peak = delta.abs().max().item()
        assert torch.isfinite(delta).all()
        errors.append((rel, peak))
    return dict(batch=b, tokens=n, heads=h, table=list(bias.table.shape), errors=errors)


def test_model(name, path, repeats, peak):
    for f, key in [
        ("config.json", "config_sha256"),
        ("model.safetensors", "weights_sha256"),
    ]:
        with (path / f).open("rb") as src:
            assert hashlib.file_digest(src, "sha256").hexdigest() == LOCK[name][key]
    net = (
        tr.AutoModel.from_pretrained(
            path,
            dtype=torch.float32,
            attn_implementation="eager",
            local_files_only=True,
            trust_remote_code=False,
            use_safetensors=True,
        )
        .eval()
        .to("mps")
    )
    if net.config.model_type == "t5":
        layers = [net.encoder.block[0].layer[0].SelfAttention]
        lengths = [(1, 7), (2, 31), (3, 64), (1, 129), (2, 251)]
    else:
        layers = [
            m
            for m in net.modules()
            if type(m).__name__ == ("SwinAttention" if MODERN else "SwinSelfAttention")
        ]
        n = net.config.window_size**2
        lengths = [(1, n), (3, n)]
    assert layers
    runs = []
    for _ in range(repeats):
        for i, layer in enumerate(layers):
            for b, n in lengths:
                runs.append(dict(layer=i, **compare(layer, b, n, peak)))
    return runs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--root", type=Path, default=Path(".cache/continuum"))
    p.add_argument("--models", nargs="+", default=list(LOCK))
    p.add_argument("--seed", type=int, default=7313)
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--peak", action="store_true")
    p.add_argument("--fetch", action="store_true")
    a = p.parse_args()
    assert (
        __debug__
        and torch.backends.mps.is_available()
        and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "0"
        and a.repeat > 0
    )
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    data = dict(
        software=runtime_info(torch),
        transformers=tr.__version__,
        seed=a.seed,
        peak=a.peak,
        repeat=a.repeat,
        metric="relative L2 and maximum absolute error",
        order=["output", "input", "table", "query", "key", "value"],
        rows=[],
    )
    for name in a.models:
        row = dict(name=name, passed=False)
        try:
            if a.fetch:
                from huggingface_hub import snapshot_download

                spec = LOCK[name]
                snapshot_download(
                    spec["model"],
                    revision=spec["revision"],
                    local_dir=a.root / name,
                    allow_patterns=["config.json", "model.safetensors"],
                )
            row["runs"] = test_model(name, a.root / name, a.repeat, a.peak)
            worst = [max(x["errors"][j][0] for x in row["runs"]) for j in range(6)]
            print("ERRORS", name, worst, flush=True)
            assert max(worst) < 5e-4, worst
            row["passed"] = True
        except Exception as e:
            traceback.print_exc()
            row["detail"] = str(e)[:160]
        data["rows"].append(row)
        a.out.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
        print("CHECK", name, row["passed"], row.get("detail", ""), flush=True)
        torch.mps.empty_cache()
    if not all(r["passed"] for r in data["rows"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
