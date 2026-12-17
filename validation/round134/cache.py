"""Every combination in a fixed storage, masking and rotary matrix."""

import itertools
import json
import sys
import os
from pathlib import Path
import torch
import metalport
from metalport.compiler import use_compiler
from metalport.attention import flash_attn_with_kvcache
from metalport.benchmark import runtime_info


def rotate(x, angle, interleave):
    a = x[..., :32].double()
    pairs = (
        a.unflatten(-1, (16, 2))
        if interleave
        else a.unflatten(-1, (2, 16)).transpose(-2, -1)
    )
    z = (
        torch.view_as_complex(pairs.contiguous())
        * torch.polar(torch.ones_like(angle), angle)[:, None]
    )
    y = torch.view_as_real(z)
    if not interleave:
        y = y.transpose(-2, -1)
    return torch.cat((y.flatten(-2), x[..., 32:].double()), -1)


def case(layout, paged, interleave, causal, capped, alibi, lse_requested=True):
    width = 288 if layout == 2 else 64
    old = 255
    added = 4
    length = old + added
    pages, slots = (2, 256) if paged else (1, 512)
    shape = [pages, slots, 2, width]
    axis = (0, 2, 4)[layout]
    shape.insert(axis, 3)
    base = torch.randn(*shape)
    storage = base.to("mps")
    kc, _, vc = storage.unbind(axis)
    q = torch.randn(added, 4, width)
    k, v = torch.randn(2, added, 2, width)
    theta = torch.randn(512, 16, dtype=torch.float64)
    slope = torch.rand(4) * 0.2 if alibi else None
    table = torch.tensor([[1, 0]], dtype=torch.int32, device="mps") if paged else None
    result = flash_attn_with_kvcache(
        q[None].to("mps"),
        kc,
        vc,
        k[None].to("mps"),
        v[None].to("mps"),
        theta.cos().float().to("mps"),
        theta.sin().float().to("mps"),
        old,
        block_table=table,
        window_size=(19, 2),
        causal=causal,
        softcap=2.25 if capped else 0.0,
        rotary_interleaved=interleave,
        alibi_slopes=slope.to("mps") if alibi else None,
        return_softmax_lse=lse_requested,
    )
    if lse_requested:
        y, lse = result
    else:
        assert type(result) is torch.Tensor
        y = result
    a, b = [rotate(t, theta[old:length], interleave) for t in (q, k)]
    keys, _, values = base.unbind(axis)
    indices = [1, 0] if paged else [0]
    for i in range(added):
        page, slot = divmod(old + i, slots)
        keys[indices[page], slot] = b[i].float()
        values[indices[page], slot] = v[i]

    def logical(t):
        return (
            t[indices]
            .flatten(0, 1)[:length]
            .double()
            .transpose(0, 1)
            .repeat_interleave(2, 0)
        )

    scores = (a.transpose(0, 1) @ logical(keys).mT) * width**-0.5
    delta = torch.arange(length)[None, :] - torch.arange(old, length)[:, None]
    if capped:
        scores = 2.25 * torch.tanh(scores / 2.25)
    if alibi:
        scores -= slope.double()[:, None, None] * delta.abs()
    scores.masked_fill_((delta < -19) | (delta > (0 if causal else 2)), -torch.inf)
    expected = (scores.softmax(-1) @ logical(values)).transpose(0, 1)
    errors = {}
    checks = [
        ("output", y[0], expected),
        ("storage", storage, base.double()),
    ]
    if lse_requested:
        checks.append(("lse", lse[0], scores.logsumexp(-1)))
    for label, actual, want in checks:
        view = actual.cpu().double()
        torch.testing.assert_close(view, want, rtol=2.0e-5, atol=2.0e-5)
        errors[label] = (view - want).abs().max().item()
    if not torch.equal(storage.select(axis, 1).cpu(), base.select(axis, 1)):
        raise AssertionError("guard region changed")
    return errors


@torch.inference_mode()
def main():
    if os.getenv("PYTORCH_ENABLE_MPS_FALLBACK") != "0":
        raise ValueError("disable fallback")
    torch.manual_seed(134)
    rows = []
    with use_compiler(), metalport.enable("mps") as state:
        for args in itertools.product(range(3), *[(False, True)] * 6):
            rows.append(dict(options=args, max_abs=case(*args)))
        if (
            state.counts["compiler/physical_cache"] != len(rows)
            or state.counts["compiler/strided_physical_cache"] != 128
        ):
            raise AssertionError("Unexpected cache copy or skipped physical read")
        report = dict(
            runtime=runtime_info(torch),
            seed=134,
            options=[
                "layout",
                "paged",
                "interleaved",
                "causal",
                "softcap",
                "alibi",
                "lse",
            ],
            cases=rows,
            calls=dict(state.counts),
        )
    print(
        len(rows),
        {k: max(r["max_abs"].get(k, 0.0) for r in rows) for k in rows[-1]["max_abs"]},
    )
    Path(sys.argv[1]).write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
