"""Exercise guarded callables and cross-graph rollback on real backbone outputs."""

import argparse
import hashlib
import os
from pathlib import Path
from unittest.mock import patch

import torch
from torch.export import Dim
import transformers

from metalport.benchmark import runtime_info
from metalport.graph import capture_dynamic, make_graphed_callables, replay_transaction
from metalport.runtime import Unsupported
from . import visible, routed
from .bf16_replay import sha, write


class Store(torch.nn.Module):
    def __init__(self, values):
        super().__init__()
        self.register_buffer("table", torch.zeros_like(values))

    def forward(self, x, mask):
        selected = mask.nonzero().flatten()
        compact = x.index_select(0, selected)
        self.table.index_copy_(0, selected, compact)
        return compact, self.table[: x.size(0)]


class Read(torch.nn.Module):
    def __init__(self, n):
        super().__init__()
        self.register_buffer("accumulator", torch.zeros(n, device="mps"))

    def forward(self, table, ids):
        self.accumulator.add_(table.sum(0))
        return table.index_select(0, ids), self.accumulator


def checked(observed, reference):
    assert isinstance(observed, tuple) and len(observed) == len(reference)
    digest = hashlib.sha256()
    elements = 0
    for x, y in zip(observed, reference, strict=True):
        assert x.is_mps and y.is_mps and x.dtype == y.dtype and x.shape == y.shape
        a, b = x.cpu(), y.cpu()
        assert torch.isfinite(a).all() and torch.equal(a, b)
        elements += a.numel()
        digest.update(bytes.fromhex(sha(a)))
    return dict(tensors=len(observed), elements=elements, sha256=digest.hexdigest())


def stages(values):
    size, width = values.shape
    write_model = Store(values).eval()
    read_model = Read(width).eval()
    expected_store = Store(values).eval()
    expected_read = Read(width).eval()
    n = Dim("rows", min=1, max=size)
    mask = torch.arange(size, device="mps") % 3 == 0
    example = values[: size - 1].contiguous()
    store = capture_dynamic(
        write_model,
        (example, mask[:-1]),
        ({0: n}, {0: n}),
        mutable_buffers=("table",),
        state_mode="journal",
    )
    ids = torch.tensor([0, 1], device="mps")
    read = capture_dynamic(
        read_model, (example, ids), ({0: n}, {}), mutable_buffers=("accumulator",)
    )
    assert (
        not write_model.table.count_nonzero()
        and not read_model.accumulator.count_nonzero()
    )
    return store, read, write_model, read_model, expected_store, expected_read


def workflow(state, values, i):
    store, read, m1, m2, r1, r2 = state
    n = (values.size(0), 3, values.size(0) - 1, 1)[i]
    x = values[:n].contiguous()
    mask = torch.arange(n, device="mps") % 2 == 0
    if i == 1:
        mask.fill_(False)
    if i == 2:
        mask.fill_(True)
    ids = torch.tensor([0, n - 1], device="mps")
    before = m1.table.clone(), m2.accumulator.clone()
    counts = store.replays, read.replays
    try:
        with replay_transaction():
            _, table = store.replay(x + 1, ~mask)
            read.replay(table, ids)
            read.replay(table, ids + 1)
    except Unsupported as exc:
        assert "out of bounds" in str(exc)
    else:
        raise AssertionError("invalid dependent read succeeded")
    assert counts == (store.replays, read.replays)
    checked((m1.table, m2.accumulator), before)
    with replay_transaction():
        compact, table = store.replay(x, mask)
        result, total = read.replay(table, ids)
    subset, ref = r1(x, mask)
    selected, sums = r2(ref, ids)
    assert (store.replays, read.replays) == (i + 1, i + 1)
    stats = checked(
        (compact, table, result, total, m1.table, m2.accumulator),
        (subset, ref, selected, sums, r1.table, r2.accumulator),
    )
    return dict(
        n=n, selected=compact.size(0), width=x.size(1), rolled_back=True, **stats
    )


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("group", choices=("visible", "routed"))
    p.add_argument("name")
    p.add_argument("output", type=Path)
    a = p.parse_args()
    if (
        not __debug__
        or os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") != "0"
        or not torch.backends.mps.is_available()
        or a.output.exists()
    ):
        p.error(
            "Use assertions, MPS, PYTORCH_ENABLE_MPS_FALLBACK=0 and a new output path"
        )
    torch.set_num_threads(1)
    torch.manual_seed(91841)
    group = visible if a.group == "visible" else routed
    spec = group.LOCK[a.name]
    loader = visible.backbone if group == visible else routed.pretrained
    net, batches, *_ = loader(a.name, a.root / a.group)
    data, other = batches[0]
    # Establish the original outputs before installing the graphed forward.
    samples = [(data.roll(i, -1).contiguous(), other.clone()) for i in range(4)]
    refs = [net(*args) for args in samples]
    compiled = make_graphed_callables(net, samples[0], num_warmup_iters=1)
    assert compiled is net
    rows = []
    with patch.object(
        net.model, "forward", side_effect=AssertionError("Python model reentry")
    ):
        try:
            compiled(data[:1], other[:1])
        except Unsupported:
            pass
        else:
            raise AssertionError("changed fixed shape accepted")
        for i, (args, ref) in enumerate(zip(samples, refs, strict=True)):
            outputs = compiled(*args)
            report = checked(outputs, ref)
            hidden = outputs[0].flatten(0, -2).contiguous()
            if i == 0:
                state = stages(hidden)
            step = workflow(state, hidden, i)
            rows.append(dict(input_sha256=sha(args[0]), outputs=report, stages=step))
            print(a.group, a.name, i, report["elements"], step["selected"], flush=True)
    assert len({row["input_sha256"] for row in rows}) == 4
    assert len({row["outputs"]["sha256"] for row in rows}) == 4
    write(
        a.output,
        dict(
            software=runtime_info(torch),
            transformers=transformers.__version__,
            group=a.group,
            name=a.name,
            checkpoint=spec,
            implicit_fallback=False,
            shape_rejected=True,
            rows=rows,
        ),
    )


if __name__ == "__main__":
    main()
