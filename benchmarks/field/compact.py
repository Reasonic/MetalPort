"""Replay data-dependent selections through transactional MPS state views."""

import argparse
import json
import os
import re
from pathlib import Path

import torch

from metalport.benchmark import runtime_info
from metalport.graph import capture_dynamic
from metalport.runtime import session, Unsupported

VIEWS = ("dense", "transpose", "step", "split", "diagonal")
OPS = (
    "masked_scatter put put_add sin cos atan asinh sinh expm1 log1p "
    "erf floor ceil round trunc frac sign reciprocal square exp_log_chain"
).split()


class Compact(torch.nn.Module):
    def __init__(self, op, view):
        super().__init__()
        self.op, self.view = op, view

    def forward(self, bank, counter, x, keep, query):
        # Logical state has 16 elements under five different physical mappings.
        if self.view == "dense":
            target = bank[0]
        elif self.view == "transpose":
            target = bank[1].T
        elif self.view == "step":
            target = bank.view(8, 8)[::2, 1::2]
        elif self.view == "split":
            target = bank.unbind(0)[2]
        else:
            target = bank.diagonal(dim1=0, dim2=2)
        counter.add_(1)
        selected = x[keep]
        slots = torch.nonzero(keep).flatten()
        if self.op == "masked_scatter":
            target.masked_scatter_(keep.view(4, 4), selected)
        elif self.op.startswith("put"):
            target.put_(slots, selected, accumulate=self.op == "put_add")
        else:
            target.add_(selected.sum() * 0.01)
            if self.op == "exp_log_chain":
                target.expm1_().log1p_()
            else:
                getattr(target, self.op + "_")()
        # Invalid read after both mutations must roll back both buffers.
        return target.index_select(0, query), selected, slots, target, counter


@torch.inference_mode()
def state_case(op, view, seed):
    gen = torch.Generator().manual_seed(seed)
    orig = torch.rand(4, 4, 4, generator=gen) * 1.5 - 0.6
    if op == "reciprocal":
        orig.abs_().add_(0.4)
    x = torch.randn(16, generator=gen)
    base = torch.arange(16)
    query = torch.tensor([2, 0, 1])
    counter = torch.tensor([5], dtype=torch.int32)
    net = Compact(op, view).eval()
    bank, tick, data, initial, q = (
        t.to("mps") for t in (orig, counter, x, base % 2 == 1, query)
    )
    width = torch.export.Dim("width", min=1, max=4)
    with session("mps") as counts:
        for mode in ("journal", "staged"):
            graph = capture_dynamic(
                net,
                (bank, tick, data, initial, q),
                ({}, {}, {}, {}, {0: width}),
                mutable_inputs=(0, 1),
                state_mode=mode,
            )
            for m, n in ((0, 1), (1, 3), (7, 2), (16, 4)):
                keep = torch.randperm(16, generator=gen) < m
                k = keep.to("mps")
                ids = torch.arange(n).flip(0)
                args = (bank, tick, data, k)
                bank.copy_(orig)
                tick.copy_(counter)
                try:
                    graph.replay(*args, (ids + 4).to("mps"))
                except Unsupported as exc:
                    assert "index" in str(exc).lower(), str(exc)
                else:
                    raise AssertionError("unguarded read")
                assert torch.equal(bank.cpu(), orig) and torch.equal(
                    tick.cpu(), counter
                )
                cpu = orig.clone()
                ref = net(cpu, counter.clone(), x, keep, ids)
                got = graph.replay(*args, ids.to("mps"))
                torch.testing.assert_close(bank.cpu(), cpu, atol=2e-6, rtol=2e-6)
                assert torch.equal(tick.cpu(), ref[-1])
                bank.zero_()
                tick.zero_()
                for a, b in zip(got, ref, strict=True):
                    torch.testing.assert_close(a.cpu(), b, atol=2e-6, rtol=2e-6)
        assert counts["graph/journal_restore"] >= 4
    return dict(valid=8, rollback=8)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("--seed", type=int, default=682309)
    p.add_argument("--baseline", action="store_true")
    p.add_argument("--slice", nargs=2, type=int, default=(1, 200))
    a = p.parse_args()
    assert (
        __debug__
        and torch.backends.mps.is_available()
        and os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] == "0"
    )
    assert 1 <= a.slice[0] <= a.slice[1] <= 200
    torch.set_num_threads(1)
    rows = []
    tests = [(state_case, o, v) for v in VIEWS for o in OPS]
    if a.slice[1] > 100:
        from .composed import score_case, MODIFIERS, FORMS

        tests.extend((score_case, o, v) for v in FORMS for o in MODIFIERS)
    for i, (fn, op, layout) in enumerate(tests, 1):
        if not a.slice[0] <= i <= a.slice[1]:
            continue
        row = dict(
            number=i, item="U11" if i <= 100 else "U07", operation=op, layout=layout
        )
        try:
            row.update(fn(op, layout, a.seed + i))
        except Exception as exc:
            row.update(
                error=type(exc).__name__,
                reason=re.sub(r" at 0x[\da-fA-F]+", "", str(exc).split("\n")[0][:170]),
            )
        rows.append(row)
        print(i, op, layout, row.get("reason", "pass"), flush=True)
    a.dest.write_text(
        json.dumps(
            dict(
                software=runtime_info(torch),
                seed=a.seed,
                implicit_fallback=False,
                rounds=rows,
            ),
            indent=1,
            allow_nan=False,
        )
        + "\n"
    )
    if not a.baseline:
        assert all("error" not in r for r in rows)


if __name__ == "__main__":
    main()
