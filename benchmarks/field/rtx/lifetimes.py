"""Observe device event edges and storage lifetimes separately from throughput."""

import argparse
import gc
import hashlib
import json
import struct
import weakref
from pathlib import Path
import torch


def digest(a, b):
    return hashlib.sha256(struct.pack("<64f", *(a.tolist() + b.tolist()))).hexdigest()


def cuda_trace(unanchored):
    c = torch.cuda
    src = torch.arange(32, device="cuda", dtype=torch.float32)
    other = -src
    flag = torch.tensor(True, device="cuda")
    state = torch.zeros_like(src)
    dst = torch.full_like(src, -99)
    pointers = [x.data_ptr() for x in (src, other, state, dst)]
    root, one, two = [c.Stream() for _ in range(3)]
    default = c.current_stream()
    pool = c.graph_pool_handle()
    g = c.CUDAGraph()
    traces = []
    memory = []
    live = []

    def observe(phase):
        c.synchronize()
        segments = [
            s for s in c.memory_snapshot() if tuple(s["segment_pool_id"]) == pool
        ]
        memory.append(
            dict(
                phase=phase,
                segments=len(segments),
                allocated=sum(s["allocated_size"] for s in segments),
                reserved=sum(s["total_size"] for s in segments),
            )
        )

    observe("initial")
    if not unanchored:
        owner = c.CUDAGraph()
        root.wait_stream(default)
        with c.graph(owner, pool=pool, stream=root):
            state.zero_()
        observe("owner")
    for bias in (2, -3):
        root.wait_stream(default)
        edges = [c.Event(enable_timing=True, external=True) for _ in range(5)]

        def body(record):
            if record:
                edges[0].record(root)
            one.wait_stream(root)
            with c.stream(one):
                tmp = torch.where(flag, src, other)
                state.copy_(tmp)
                if record:
                    edges[1].record()
            two.wait_stream(one)
            with c.stream(two):
                state.add_(bias)
                if record:
                    edges[2].record()
            root.wait_stream(two)
            dst[2:24].copy_(state[3:25])
            if record:
                edges[3].record(root)
            one.wait_stream(root)
            with c.stream(one):
                state[16:].zero_()
                if record:
                    edges[4].record()
            root.wait_stream(one)
            return tmp

        with c.stream(root):
            for _ in range(3):
                body(False)
            for event in edges:
                event.record()
        default.wait_stream(root)
        observe("warm")
        try:
            with c.graph(g, pool=pool, stream=root):
                scratch = body(True)
        except RuntimeError as exc:
            if not unanchored or bias != -3 or "use_count > 0" not in str(exc):
                raise
            return dict(
                recapture_error=str(exc).split(" at ")[0],
                pool=memory,
                first_phase=len(traces),
            )
        assert g.pool() == pool
        observe("captured")
        assert memory[-1]["allocated"] >= scratch.nbytes
        for i in range(24):
            flag.fill_(bool(i % 2))
            src.add_(1)
            other.sub_(2)
            g.replay()
            done = default.record_event()
            done.synchronize()
            assert all(e.query() for e in edges)
            us = [round(1000 * edges[0].elapsed_time(e), 4) for e in edges]
            assert us == sorted(us) and us[-1] > 0
            traces.append(dict(offset_us=us, sha256=digest(state, dst)))
            if i == 0:
                observe("first")
        observe("last")
        assert pointers == [x.data_ptr() for x in (src, other, state, dst)]
        assert torch.equal(scratch, src)
        live.append((scratch[1:10], src[1:10].clone()))
        del scratch
        g.reset()
        observe("reset")
        assert memory[-1]["allocated"] > 0
        assert all(torch.equal(view, control) for view, control in live)
    assert live[0][0].data_ptr() != live[1][0].data_ptr()
    if not unanchored:
        owner.reset()
        observe("owner_reset")
        assert memory[-1]["allocated"] > 0
    live.clear()
    del g
    gc.collect()
    c.empty_cache()
    observe("released")
    assert memory[-1]["reserved"] == 0
    return dict(
        events=["start", "select_copy", "add", "slice_copy", "overlap_zero"],
        streams=[0, 1, 2, 0, 1],
        replays=traces,
        pool=memory,
        escaped_views_preserved=True,
    )


def metal_trace():
    from metalport.graph import capture_dynamic, graph_pool_handle

    class Add(torch.nn.Module):
        def forward(self, t, x):
            t.add_(x)
            return t.square()

    pool = graph_pool_handle()
    ref = weakref.ref(pool)
    buf = torch.arange(64, device="mps", dtype=torch.float32)
    a, b = buf[:32], buf[32:]

    def make():
        return capture_dynamic(
            Add().eval(), (a, b), ({}, {}), mutable_inputs=(0,), pool=pool
        )

    reports = []
    first, second = make(), make()
    old = first.replay(a, b)
    snap = old.clone()
    reports.append([pool.stage_bytes, pool.stage_reuses])
    for g in (second, first):
        g.replay(a, b)
        reports.append([pool.stage_bytes, pool.stage_reuses])
    assert torch.equal(old, snap) and reports == [[128, 0], [128, 1], [128, 2]]
    first.reset()
    pool = None
    assert ref() is not None
    second.reset()
    gc.collect()
    assert ref() is None and torch.equal(old, snap)
    return dict(
        stage_bytes_and_reuses=reports,
        last_reset_freed_pool=True,
        output_preserved=True,
    )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("device", choices=["cuda", "mps"])
    parser.add_argument("--unanchored", action="store_true")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run with checks enabled")
    if args.device == "cuda":
        data = cuda_trace(args.unanchored)
        original = json.loads(Path("evidence/field/u117/ordered.json").read_text())
        if "replays" in data:
            assert [e["sha256"] for e in data["replays"]] == original["replay_sha256"]
    else:
        data = metal_trace()
    data.update(torch=torch.__version__, device=args.device)
    args.out.write_text(json.dumps(data, indent=2) + "\n")
    print(data.get("pool", data.get("stage_bytes_and_reuses")))


if __name__ == "__main__":
    main()
