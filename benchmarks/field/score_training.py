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


def compare(layer, b, n, peak, second=False, backend="streaming"):
    bias, qkv, proj, scale, kwargs = layer_inputs(layer, n)
    h = bias.table.size(1)
    x = torch.randn(b, n, qkv[0].in_features, device="mps", requires_grad=True)
    variables = [x, bias.table, *(f.weight for f in qkv)]
    expected = layer(x, **kwargs)[0]
    dy = torch.randn_like(expected)
    if second:
        direction = [torch.randn_like(t) / t.shape[-1]**0.5 for t in variables]

        def differentiate(value):
            # Include output curvature so both the attention Hessian and
            # the derivative with respect to the incoming gradient matter.
            loss = (value * dy).sum() + 0.125 * value.square().sum()
            first = torch.autograd.grad(loss, variables, create_graph=True)
            hvp = torch.autograd.grad(first, variables, grad_outputs=direction)
            return (*first, *hvp)

        ref = differentiate(expected)
    elif peak:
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
        native_scores = backend != "streaming"
        result = compile_attention(bias)(q, k, v, scale=scale, aux=peak, score_backend=backend)
        assert counts["compiler/native_scores"] == int(bool(native_scores))
        out = (result[0] if peak else result).transpose(1, 2).reshape(b, n, -1)
        actual = proj(out) if proj is not None else out
        if second:
            got = differentiate(actual)
            if native_scores:
                assert counts["compiler/score_map_double_backward"] == 1
            else:
                assert counts["compiler/attention_double_backward"] == 1
                assert counts["compiler/score_capture_double_backward"] == 1
        elif peak:
            maxima = result[1][..., 1]
            torch.testing.assert_close(maxima, peak_ref, atol=5e-5, rtol=5e-5)
            got = torch.autograd.grad((actual, maxima), variables, (dy, upstream))
            assert counts["compiler/score_map_backward" if native_scores else "compiler/attention_peak_backward"] == 1
        else:
            got = torch.autograd.grad(actual, variables, dy)
        assert counts["compiler/score_map" if native_scores else "compiler/attention_autograd"] == 1
    errors = []
    for a, e in zip([actual, *got], [expected, *ref], strict=True):
        assert a.shape == e.shape and a.is_mps and e.is_mps
        delta = (a - e).detach()
        rel = (delta.norm() / e.detach().norm().clamp_min(1e-7)).item()
        peak = delta.abs().max().item()
        assert torch.isfinite(delta).all()
        errors.append((rel, peak))
    return dict(batch=b, tokens=n, heads=h, table=list(bias.table.shape), errors=errors)


def test_model(name, path, repeats, peak, second=False, backend="streaming", tokens=None):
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
        if tokens is not None:
            lengths = [(1, n) for n in tokens]
    else:
        if tokens is not None:
            raise ValueError("Custom lengths require T5. Swin uses fixed windows.")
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
                runs.append(dict(layer=i, **compare(layer, b, n, peak, second, backend)))
    return runs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--root", type=Path, default=Path(".cache/continuum"))
    p.add_argument("--models", nargs="+", default=list(LOCK))
    p.add_argument("--lengths", type=int, nargs="+", help="T5 sequence lengths at batch one")
    p.add_argument("--seed", type=int, default=7313)
    p.add_argument("--repeat", type=int, default=1)
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--peak", action="store_true")
    modes.add_argument("--second", action="store_true", help="check Hessian-vector products")
    p.add_argument("--native-scores", action="store_true", help="Use native MPS QK reduction order")
    p.add_argument("--compensated", action="store_true", help="Test compensated QK dots with native FP32 reductions")
    p.add_argument("--fetch", action="store_true")
    a = p.parse_args()
    if a.lengths is not None:
        if not set(a.models) <= {"flanbase", "t5base"}:
            p.error("--lengths requires --models flanbase and/or t5base")
        if any(n < 1 or 12 * n * n > 2**24 for n in a.lengths):
            p.error("Expected positive lengths within the 12-head score budget")
    backend = "compensated" if a.compensated else "native" if a.native_scores else "streaming"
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
        second=a.second,
        repeat=a.repeat,
        lengths=a.lengths,
        native_scores=a.native_scores or a.compensated,
        compensated=a.compensated,
        metric="relative L2 and maximum absolute error",
        order=["output", "input", "table", "query", "key", "value"],
        rows=[],
    )
    if a.second:
        data["order"] += ["hvp_" + name for name in data["order"][1:]]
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
            row["runs"] = test_model(name, a.root / name, a.repeat, a.peak, a.second, backend, a.lengths)
            worst = [max(x["errors"][j][0] for x in row["runs"]) for j in range(len(data["order"]))]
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
