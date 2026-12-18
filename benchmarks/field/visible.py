"""Joint U11/U07 panel for returned probabilities, score reductions and cache updates."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import traceback

import torch
from torch import nn
from torch.export import Dim

from metalport.benchmark import runtime_info
from metalport.graph import capture_dynamic
from metalport.runtime import session, Unsupported

LOCK = json.loads(Path(__file__).with_name("visible-lock.json").read_text())


class Inspect(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.kind = model.config.model_type

    def forward(self, x, other):
        opts = dict(output_attentions=True, return_dict=True)
        if self.kind in ("bart", "t5"):
            y = self.model(
                x,
                decoder_input_ids=other,
                decoder_attention_mask=torch.ones_like(other),
                use_cache=False,
                **opts,
            )
            return (
                y.last_hidden_state,
                y.encoder_last_hidden_state,
                *y.encoder_attentions,
                *y.decoder_attentions,
                *y.cross_attentions,
            )
        if self.kind in ("swin", "dinov2_with_registers"):
            y = self.model(pixel_values=x, **opts)
        else:
            y = self.model(input_ids=x, attention_mask=other, **opts)
        return (y.last_hidden_state, *y.attentions)


def backbone(name, root):
    import transformers as hf

    specs = LOCK[name]
    path = root / name
    for file, field in (
        ("model.safetensors", "weights_sha256"),
        ("config.json", "config_sha256"),
    ):
        with (path / file).open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == specs[field]
    model = hf.AutoModel.from_pretrained(
        path,
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        attn_implementation="eager",
        dtype=torch.float32,
    )
    cfg = model.config
    b, m, n = (
        Dim("batch", min=1, max=3),
        Dim("tokens", min=6, max=97),
        Dim("decoder", min=3, max=29),
    )
    batches = []
    for batch, src, dst in (
        (2, 17, 7),
        (1, 6, 11),
        (3, 43, 3),
        (1, 97, 29),
        (2, 23, 9),
    ):
        if name in ("regs", "swin"):
            args = (torch.randn(batch, 3, 224, 224), torch.ones(batch))
            shapes = ({0: b}, {0: b})
        else:
            x = torch.randint(5, 25 if name == "esm" else cfg.vocab_size, (batch, src))
            if name in ("flan", "bart"):
                y = torch.randint(5, cfg.vocab_size, (batch, dst))
                shapes = ({0: b, 1: m}, {0: b, 1: n})
            else:
                y = torch.ones_like(x)
                y[0, -(src // 4) :] = 0
                shapes = ({0: b, 1: m},) * 2
            args = x, y
        batches.append(tuple(t.to("mps") for t in args))
    return Inspect(model).eval().to("mps"), batches, shapes


def verify(net, batches, shapes, row):
    # Trace before the first eager call to avoid specializing Python cache keys.
    g = capture_dynamic(net, batches[0], shapes, fuse_attention=True)
    gold = [net(*args) for args in batches]
    row["outputs"] = len(gold[0])
    row["sites"] = g.fusions
    errors = []
    with session("mps") as counts:
        for args, ref in zip(batches, gold, strict=True):
            outputs = g.replay(*args)
            for value, want in zip(outputs, ref, strict=True):
                assert (
                    value.is_mps
                    and value.shape == want.shape
                    and value.dtype == want.dtype
                )
                if not want.is_floating_point():
                    assert torch.equal(value, want)
                    continue
                err = float(
                    (value.float() - want.float()).norm()
                    / want.float().norm().clamp_min(1e-7)
                )
                assert err < 1e-4, err
                errors.append(err)
                if row["group"] != "models":
                    torch.testing.assert_close(value, want, rtol=5e-5, atol=6e-6)
        assert (
            g.replays == len(batches)
            and counts["compiler/fused_region"] == len(batches) * g.fusions
        )
        visible = counts["compiler/attention_weights"]
        if row["group"] != "reductions" and row["name"] != "scores":
            assert visible >= len(batches), "No fused weight outputs"
        row.update(
            max_relative=max(errors),
            replays=g.replays,
            calls=counts["compiler/fused_region"],
            weights=visible,
            comparisons=len(errors),
        )


def run(groups):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--root", type=Path, default=Path(".cache/visible"))
    parser.add_argument("--only", nargs="+")
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    if (
        not __debug__
        or not torch.backends.mps.is_available()
        or os.getenv("PYTORCH_ENABLE_MPS_FALLBACK") != "0"
    ):
        parser.error("Use MPS with assertions on and implicit fallback disabled")
    import transformers

    report = dict(
        software=runtime_info(torch),
        transformers=transformers.__version__,
        implicit_fallback=False,
        rows=[],
    )
    if args.fetch:
        from huggingface_hub import snapshot_download

        for name, spec in LOCK.items():
            snapshot_download(
                spec["model"],
                revision=spec["revision"],
                local_dir=args.root / name,
                allow_patterns=["config.json", "model.safetensors"],
            )
    torch.set_num_threads(1)
    with torch.inference_mode():
        for group, cases in groups.items():
            for name in cases:
                if args.only and name not in args.only and group not in args.only:
                    continue
                row = dict(group=group, name=name, passed=False)
                torch.manual_seed(30170 + sum(map(ord, name)))
                try:
                    if group == "models":
                        verify(*backbone(name, args.root), row)
                    elif group == "state":
                        state(name, row)
                    else:
                        verify(*examples(group, name), row)
                    row["passed"] = True
                except Exception as exc:
                    if args.trace:
                        traceback.print_exc()
                    row.update(
                        error=type(exc).__name__,
                        detail=str(exc).strip().splitlines()[0][:190]
                        if str(exc).strip()
                        else "unspecified",
                    )
                report["rows"].append(row)
                print(
                    "CASE",
                    name,
                    "pass" if row["passed"] else row["error"],
                    row.get("detail", ""),
                    flush=True,
                )
                args.output.write_text(
                    json.dumps(report, indent=2, allow_nan=False) + "\n"
                )
    if not report["rows"] or not all(r["passed"] for r in report["rows"]):
        raise SystemExit(1)


WEIGHTS = (
    "weights",
    "scores",
    "mean_heads",
    "log_weights",
    "entropy",
    "prefix",
    "transpose",
    "mass",
    "second_value",
    "max_weight",
    "masked",
)
REDUCTIONS = (
    "center",
    "standardize",
    "norm",
    "logsumexp",
    "amax",
    "variance",
    "mean_gate",
    "range",
    "softmax_score",
    "log_softmax",
    "cumulative",
)
SPARSE = (
    "weighted",
    "reverse",
    "keepdim",
    "row",
    "column",
    "vecdot",
    "inner",
    "einsum",
)
UPDATES = (
    "copy",
    "slice",
    "transpose_copy",
    "packed",
    "index",
    "scatter",
    "add",
    "scale",
    "ema",
    "reset",
    "masked_reset",
    "rolling",
)


class Observe(nn.Module):
    def __init__(self, group, name):
        super().__init__()
        self.group, self.name = group, name

    def forward(self, q, k, v):
        s = (q @ k.transpose(-2, -1)) * 0.25
        name = self.name
        if self.group == "sparse":
            top, ids = s.topk(5)
            w = top.softmax(-1)
            bank = v.unsqueeze(-3).expand(*ids.shape[:-1], v.size(-2), v.size(-1))
            picks = bank.gather(-2, ids.unsqueeze(-1).expand(*ids.shape, v.size(-1)))
            if name == "row":
                out = (w.unsqueeze(-2) @ picks).squeeze(-2)
            elif name == "column":
                out = (picks.transpose(-1, -2) @ w.unsqueeze(-1)).squeeze(-1)
            elif name == "vecdot":
                out = torch.linalg.vecdot(picks, w.unsqueeze(-1), dim=-2)
            elif name == "inner":
                out = (picks.transpose(-1, -2) * w.unsqueeze(-2)).sum(-1)
            elif name == "einsum":
                out = torch.einsum("...k,...kd->...d", w, picks)
            elif name == "reverse":
                out = (picks * w.unsqueeze(-1)).sum(-2)
            else:
                out = (w.unsqueeze(-1) * picks).sum(-2, keepdim=name == "keepdim")
            return out, ids, w
        if name == "center":
            s = s - s.mean(-1, keepdim=True)
        elif name == "standardize":
            s = (s - s.mean(-1, True)) / (s.std(-1, keepdim=True) + 1e-5)
        elif name == "norm":
            s = s / s.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        elif name == "logsumexp":
            s = s - s.logsumexp(-1, True)
        elif name == "amax":
            s = s - s.amax(-1, True)
        elif name == "variance":
            s = s / (1 + s.var(-1, keepdim=True))
        elif name == "mean_gate":
            s = s * s.mean(-1, True).sigmoid()
        elif name == "range":
            s = s / (s.amax(-1, True) - s.amin(-1, True) + 1e-6)
        elif name == "softmax_score":
            s = s.softmax(-1) * 2
        elif name == "log_softmax":
            s = s.log_softmax(-1).tanh()
        elif name == "cumulative":
            s = s.cumsum(-1) * 0.1
        elif name == "masked":
            s = s.masked_fill(s < -1.75, -torch.inf)
        p = s.softmax(-1)
        out = p @ v
        if self.group == "reductions":
            return (out,)
        if name == "scores":
            return out, s
        if name == "mean_heads":
            return out, p.mean(1)
        if name == "log_weights":
            return out, p.log()
        if name == "entropy":
            return out, -(p * p.log()).sum(-1)
        if name == "prefix":
            return out, p.cumsum(-1)
        if name == "transpose":
            return out, p.transpose(-2, -1)
        if name == "mass":
            return out, p[..., 1:4].sum(-1)
        if name == "second_value":
            return out, p @ k
        if name == "max_weight":
            return out, p.amax(-1)
        return out, p


def examples(group, name):
    b, m, n = (
        Dim("batch", min=1, max=3),
        Dim("queries", min=2, max=49),
        Dim("keys", min=7, max=513),
    )
    batches = []
    for batch, q, kv in ((2, 9, 19), (1, 2, 7), (3, 17, 128), (2, 49, 513), (2, 9, 19)):
        batches.append(
            tuple(
                torch.randn(batch, 3, s, d, device="mps")
                for s, d in ((q, 16), (kv, 16), (kv, 23))
            )
        )
    return (
        Observe(group, name).eval(),
        batches,
        ({0: b, 2: m}, {0: b, 2: n}, {0: b, 2: n}),
    )


class Cache(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode

    def forward(self, q, kv, patch, idx, read):
        n = self.mode
        if n == "copy":
            kv.copy_(patch)
        elif n == "slice":
            kv[:, :, :, : patch.size(3)].copy_(patch)
        elif n == "transpose_copy":
            kv.transpose(2, 3).copy_(patch.transpose(2, 3))
        elif n == "packed":
            kv.view(-1, 16).copy_(patch.view(-1, 16))
        elif n == "index":
            kv.index_copy_(3, idx, patch)
        elif n == "scatter":
            kv.scatter_(3, idx.view(1, 1, 1, -1, 1).expand_as(patch), patch)
        elif n == "add":
            kv.add_(patch)
        elif n == "scale":
            kv.mul_(patch)
        elif n == "ema":
            kv.lerp_(patch, 0.25)
        elif n == "reset":
            kv.zero_()
        elif n == "masked_reset":
            kv.masked_fill_(patch < 0, 0.0)
        elif n == "rolling":
            kv.copy_(kv.roll(-1, 3))
            kv[:, :, :, -1:].copy_(patch[:, :, :, :1])
        k, v = kv.unbind(0)
        # A read after the write lets us check recovery on a failed step.
        keys = k.index_select(2, read)
        weights = ((q @ keys.transpose(-2, -1)) * 0.25).softmax(-1)
        return weights @ v.index_select(2, read), weights


def state(name, row):
    import inspect

    b, m = Dim("batch", min=1, max=3), Dim("queries", min=2, max=24)
    varying = name in ("index", "scatter", "slice")
    axes = ({0: b, 2: m}, {1: b}, {1: b, 3: m} if varying else {1: b}, {0: m}, {})

    def inputs(batch, queries, cache):
        return (
            torch.randn(batch, 2, queries, 16, device="mps"),
            cache,
            torch.randn(2, batch, 2, queries if varying else 24, 16, device="mps"),
            torch.randperm(24, device="mps")[:queries].clone(),
            torch.randperm(24, device="mps"),
        )

    net = Cache(name).eval()
    cache = torch.randn(2, 2, 2, 24, 16, device="mps")
    kwargs = (
        {"mutable_inputs": (1,)}
        if "mutable_inputs" in inspect.signature(capture_dynamic).parameters
        else {}
    )
    snap = cache.clone()
    g = capture_dynamic(net, inputs(2, 7, cache), axes, fuse_attention=True, **kwargs)
    assert torch.equal(cache, snap)
    cache = torch.randn(2, 3, 2, 24, 16, device="mps")
    errors = []
    count = 0
    with session("mps") as stats:
        for batch, queries in ((2, 5), (1, 2), (3, 17), (2, 24), (3, 11)):
            data = inputs(batch, queries, cache[:, :batch].contiguous())
            q, kv, patch, idx, read = data
            before = kv.clone()
            bad = read.clone()
            bad[0] = 24
            try:
                g.replay(q, kv, patch, idx, bad)
            except Unsupported as exc:
                assert "index" in str(exc)
                count += 1
            else:
                raise AssertionError("Invalid cache read accepted")
            assert torch.equal(before, kv)
            expected = net(q, before, patch, idx, read)
            actual = g.replay(*data)
            torch.testing.assert_close(kv, before, rtol=0, atol=0)
            cache[:, :batch].copy_(kv)
            for val, ref in zip(actual, expected, strict=True):
                torch.testing.assert_close(val, ref, rtol=4e-5, atol=6e-6)
                errors.append(float((val - ref).norm() / ref.norm().clamp_min(1e-7)))
        assert (
            stats["compiler/fused_region"]
            == stats["compiler/attention_weights"]
            == g.replays
            == 5
        )
    row.update(
        max_relative=max(errors),
        sites=g.fusions,
        replays=5,
        calls=5,
        weights=5,
        rollback=count,
        comparisons=10,
    )


GROUPS = dict(
    weights=WEIGHTS, reductions=REDUCTIONS, sparse=SPARSE, state=UPDATES, models=LOCK
)
if __name__ == "__main__":
    run(GROUPS)
