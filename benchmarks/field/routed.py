"""Joint U11 and U07 checks with changing selected keys and changing shapes."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import traceback

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch import nn
from torch.export import Dim
from torch.nn import functional as F

from metalport.benchmark import runtime_info
from metalport.graph import capture_dynamic
from metalport.runtime import session, Unsupported

LOCK = json.loads(Path(__file__).with_name("routing-lock.json").read_text())

LAYOUT = (
    "matrix",
    "batched",
    "bmm",
    "windows",
    "blocks",
    "window_bias",
    "window_mask",
    "shared_keys",
    "shared_batch",
    "shared_queries",
)
SDPA = (
    "sdpa_batched",
    "sdpa_windows",
    "sdpa_blocks",
    "sdpa_causal",
    "sdpa_mask",
    "sdpa_bias",
    "sdpa_shared_batch",
    "sdpa_scaled",
)
ACTIVATIONS = {
    "leaky": lambda x: F.leaky_relu(x, 0.125),
    "hard_tanh": lambda x: F.hardtanh(x, -0.25, 0.625),
    "hard_sigmoid": F.hardsigmoid,
    "hard_swish": F.hardswish,
    "log_sigmoid": F.logsigmoid,
    "hard_shrink": lambda x: F.hardshrink(x, 0.25),
    "soft_shrink": lambda x: F.softshrink(x, 0.375),
    "gelu_tanh": lambda x: F.gelu(x, approximate="tanh"),
    "addcmul": lambda x: torch.addcmul(x, x, x, value=-0.125),
}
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
GUARDS = (
    "gather",
    "gather_view",
    "gather_derived",
    "select",
    "select_slice",
    "take",
    "embedding_view",
    "embedding_offset",
)


def selected(scores, values, k, mode):
    scores, ids = scores.topk(k, dim=-1)
    bank = values.unsqueeze(-3).expand(
        *ids.shape[:-1], values.size(-2), values.size(-1)
    )
    picks = bank.gather(-2, ids.unsqueeze(-1).expand(*ids.shape, values.size(-1)))
    w = scores.softmax(-1)
    if mode == "row":
        out = (w.unsqueeze(-2) @ picks).squeeze(-2)
    elif mode == "column":
        out = (picks.transpose(-1, -2) @ w.unsqueeze(-1)).squeeze(-1)
    elif mode == "vecdot":
        out = torch.linalg.vecdot(picks, w.unsqueeze(-1), dim=-2)
    elif mode == "inner":
        out = (picks.transpose(-1, -2) * w.unsqueeze(-2)).sum(-1)
    elif mode == "einsum":
        out = torch.einsum("...k,...kd->...d", w, picks)
    elif mode == "reverse":
        out = (picks * w.unsqueeze(-1)).sum(-2)
    elif mode == "keepdim":
        out = (w.unsqueeze(-1) * picks).sum(-2, keepdim=True)
    else:
        out = (w.unsqueeze(-1) * picks).sum(-2)
    return out, ids


class Sparse(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode

    def forward(self, q, k, v):
        return selected((q @ k.transpose(-2, -1)) * 0.25, v, 5, self.mode)


class Routed(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode

    def forward(self, q, k, v, route, extra):
        mode = self.mode
        ids = route.topk(7, dim=-1).indices
        k = k.gather(-2, ids.unsqueeze(-1).expand(*ids.shape, k.size(-1)))
        v = v.gather(-2, ids.unsqueeze(-1).expand(*ids.shape, v.size(-1)))
        if mode in SDPA:
            mask = extra if mode in ("sdpa_mask", "sdpa_bias") else None
            result = F.scaled_dot_product_attention(
                q,
                k,
                v,
                mask,
                is_causal=mode == "sdpa_causal",
                scale=0.175 if mode == "sdpa_scaled" else None,
            )
            return result, ids
        product = torch.bmm if mode == "bmm" else torch.matmul
        logits = product(q, k.transpose(-2, -1)) * 0.25
        if mode == "window_bias":
            logits = logits + extra
        if mode == "window_mask":
            logits = logits.masked_fill(~extra, -torch.inf)
        if mode in ACTIVATIONS:
            logits = ACTIVATIONS[mode](logits)
        return product(logits.softmax(-1), v), ids


class Guards(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode

    def forward(self, q, bank, route):
        mode = self.mode
        if mode in ("select", "select_slice"):
            idx = route[:, 0] if mode == "select_slice" else route
            k = bank.index_select(0, idx)
        elif mode in ("embedding_view", "embedding_offset"):
            idx = route.reshape(-1) if mode == "embedding_view" else route + 1
            k = F.embedding(idx, bank)
        else:
            idx = route
            if mode == "gather_view":
                idx = idx.reshape(-1, 1).expand(-1, bank.size(1))
            if mode == "gather_derived":
                idx = route + 1
            k = (
                torch.take_along_dim(bank, idx, dim=0)
                if mode == "take"
                else bank.gather(0, idx)
            )
        k = k[None, None, :, :]
        return F.scaled_dot_product_attention(q, k, k), k


def attention_inputs(mode):
    sparse = mode in SPARSE
    batch = Dim("batch", min=1, max=3)
    m, n = Dim("queries", min=2, max=71), Dim("keys", min=8, max=160)
    dims = {
        "matrix": 0,
        "batched": 1,
        "bmm": 1,
        "sdpa_batched": 1,
        "blocks": 4,
        "sdpa_blocks": 4,
    }
    prefix = dims.get(mode, 3 if mode.startswith(("window", "sdpa_")) else 2)
    if mode == "sdpa_shared_batch":
        prefix = 2
    qaxes = {0: batch} if prefix and mode != "shared_queries" else {}
    kaxes = (
        {0: batch}
        if prefix and mode not in ("shared_batch", "sdpa_shared_batch")
        else {}
    )
    shapes = ({**qaxes, prefix: m}, {**kaxes, prefix: n}, {**kaxes, prefix: n})
    if not sparse:
        shapes = (*shapes, {**kaxes, prefix: n}, {**qaxes, prefix: m})
    batches = []
    for b, q, k in [(2, 9, 21), (1, 2, 8), (3, 17, 129), (2, 71, 160), (2, 9, 21)]:
        base = [b, 2, 3, 2][:prefix]
        qp, kp = base.copy(), base.copy()
        if mode == "shared_queries":
            qp[0] = 1
        if mode in ("shared_batch", "sdpa_shared_batch"):
            kp[0] = 1
        if mode == "shared_keys":
            kp[-1] = 1
        args = (
            torch.randn(*qp, q, 16),
            torch.randn(*kp, k, 16),
            torch.randn(*kp, k, 16),
        )
        if not sparse:
            bias = torch.randn(*qp, q, 7)
            if mode in ("window_mask", "sdpa_mask"):
                bias = bias > 0
                bias[..., 0] = True
            args = (*args, torch.randn(*kp, k), bias)
        batches.append(tuple(t.to("mps") for t in args))
    return (Sparse if sparse else Routed)(mode).eval(), batches, shapes


def guard_inputs(mode):
    n = Dim("source", min=8, max=128)
    m = Dim("routes", min=2, max=32)
    batches = []
    for length, rows in ((23, 7), (8, 2), (67, 17), (128, 32), (23, 7)):
        shape = (rows,)
        if mode in ("gather", "take", "gather_derived"):
            shape = (rows, 16)
        if mode == "select_slice":
            shape = (rows, 2)
        ids = torch.randint(0, length - 1, shape, device="mps")
        batches.append(
            (
                torch.randn(1, 1, 4, 16, device="mps"),
                torch.randn(length, 16, device="mps"),
                ids,
            )
        )
    return Guards(mode).eval(), batches, ({}, {0: n}, {0: m})


class Retrieval(nn.Module):
    """Use the unmodified backbone's hidden states as a retrieval bank."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, data, q):
        hidden = self.model(data, return_dict=False)[0]
        logits = (q @ hidden.transpose(-2, -1)) * (q.size(-1) ** -0.5)
        out, ids = selected(logits, hidden, 4, "weighted")
        return out, ids, hidden


def pretrained(name, root):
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
        add_pooling_layer=False,
    )
    cfg = model.config
    batch = Dim("batch", min=1, max=3)
    tokens = Dim("tokens", min=8, max=128)
    queries = Dim("queries", min=2, max=32)
    vision = cfg.model_type == "vit"
    batches = []
    for b, n, m in [(2, 17, 5), (1, 8, 2), (3, 65, 13), (2, 128, 32), (2, 17, 5)]:
        data = (
            torch.randn(b, 3, 224, 224)
            if vision
            else torch.randint(100, cfg.vocab_size, (b, n))
        )
        batches.append(
            (data.to("mps"), torch.randn(b, m, cfg.hidden_size, device="mps"))
        )
    shapes = ({0: batch} if vision else {0: batch, 1: tokens}, {0: batch, 1: queries})
    return Retrieval(model).eval().to("mps"), batches, shapes, cfg.num_hidden_layers + 1


GROUPS = {
    "layout": LAYOUT,
    "sdpa": SDPA,
    "scores": tuple(ACTIVATIONS),
    "sparse": SPARSE,
    "guards": GUARDS,
    "models": tuple(LOCK),
}


class StopInvalidRead(TorchDispatchMode):
    """The baseline must never actually issue an unsafe MPS command."""

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func in (
            torch.ops.aten.gather.default,
            torch.ops.aten.take_along_dim.default,
            torch.ops.aten.embedding.default,
            torch.ops.aten.index_select.default,
        ):
            raise AssertionError(f"Unchecked route reached {func}")
        return func(*args, **(kwargs or {}))


def check(group, name, root, row):
    torch.manual_seed(72473 + sum(map(ord, name)))
    expected = 1
    if group == "models":
        net, batches, axes, expected = pretrained(name, root)
    elif group == "guards":
        net, batches, axes = guard_inputs(name)
    else:
        net, batches, axes = attention_inputs(name)
    gold = [net(*args) for args in batches]
    if name == "sdpa_scaled":
        # Some MPS builds reuse a preceding default scale for the same shapes.
        # Check the requested scale independently, retaining both measurements.
        drift = []
        for j, ((q, k, v, _, _), (eager, idx)) in enumerate(
            zip(batches, gold, strict=True)
        ):
            indices = idx.cpu().unsqueeze(-1).expand(*idx.shape, k.size(-1))
            keys = k.cpu().double().gather(-2, indices)
            values = v.cpu().double().gather(-2, indices)
            reference = ((q.cpu().double() @ keys.transpose(-2, -1)) * 0.175).softmax(
                -1
            ) @ values
            ref = reference.float().to("mps")
            drift.append(float((ref - eager).norm() / ref.norm()))
            gold[j] = (ref, idx)
        row["eager_vs_fp64"] = drift
    row["expected"] = expected
    graph = capture_dynamic(net, batches[0], axes, fuse_attention=True)
    row["sites"] = graph.fusions
    assert graph.fusions == expected, (
        f"Expected {expected} fused sites, found {graph.fusions}"
    )
    errors = []
    rejected = 0
    with session("mps") as counts:
        for j, (args, ref) in enumerate(zip(batches, gold, strict=True)):
            y = graph.replay(*args)
            for i, (out, t) in enumerate(zip(y, ref, strict=True)):
                assert (
                    out.device == t.device
                    and out.dtype == t.dtype
                    and out.shape == t.shape
                )
                if i == 1:
                    assert torch.equal(out, t), "Route or bank mismatch"
                else:
                    err = float((out - t).norm() / t.norm().clamp_min(1e-8))
                    errors.append(err)
                    assert err < 1e-4, err
                    if group != "models":
                        torch.testing.assert_close(out, t, rtol=4e-5, atol=6e-6)
            if group == "guards":
                bad = args[-1].clone()
                bad[0] = args[1].size(0) if j % 2 else -2
                try:
                    with StopInvalidRead():
                        graph.replay(*args[:-1], bad)
                except Unsupported as exc:
                    assert "index" in str(exc).lower(), str(exc)
                    rejected += 1
                else:
                    raise AssertionError("Invalid route accepted")
        assert counts["compiler/fused_region"] == len(batches) * expected
        assert graph.replays == len(batches)
        if group in ("models", "sparse"):
            assert counts["compiler/selected_attention"] == len(batches)
        row.update(
            replays=graph.replays,
            calls=counts["compiler/fused_region"],
            errors=errors,
            rejected=rejected,
            selected=counts["compiler/selected_attention"],
        )
    if group != "guards":
        assert not torch.equal(gold[0][1], gold[-1][1])
    row["passed"] = True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--root", type=Path, default=Path(".cache/routed"))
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

    result = dict(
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
        for group, cases in GROUPS.items():
            for name in cases:
                if args.only and name not in args.only and group not in args.only:
                    continue
                row = dict(group=group, name=name, passed=False)
                try:
                    check(group, name, args.root, row)
                except Exception as e:
                    if args.trace:
                        traceback.print_exc()
                    row.update(
                        error=type(e).__name__,
                        detail=str(e).strip().splitlines()[0][:240]
                        if str(e).strip()
                        else "unspecified",
                    )
                result["rows"].append(row)
                print(
                    "CASE",
                    name,
                    "pass" if row["passed"] else row["error"],
                    row.get("detail", ""),
                    flush=True,
                )
                args.output.write_text(json.dumps(result, indent=2) + "\n")
    if not result["rows"] or not all(r["passed"] for r in result["rows"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
