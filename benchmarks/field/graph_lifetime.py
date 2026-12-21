"""Three queues, changing predicates, overlapping ranges, reset and recapture."""

import argparse
import hashlib
import json
import os
import struct
from pathlib import Path

import torch


def metal(inputs):
    import metalport
    from metalport.graph import CUDAGraph, graph, graph_pool_handle
    from metalport.graph_commands import CommandGraph

    flag, src, other, state, dst = inputs
    with metalport.enable("mps", native_streams=True) as session:
        root = session.default_queue()
        first, second = session.new_stream(), session.new_stream()
        g, pool, plan = CUDAGraph(backend="aten"), graph_pool_handle(), CommandGraph()
        snapshots, events = [], []
        for bias in (2, -3):
            with graph(g, pool=pool):
                state.add_(bias)
            plan.select(state, flag, src, other, stream=first)
            plan.launch(g, stream=second, writes=(state,))
            plan.copy(dst[2:24], state[3:25]).zero(state[16:], stream=first)
            assert plan.dependencies == ((), (0,), (0, 1), (1, 2))
            for i in range(24):
                prepare(inputs, i)
                done = plan.replay(wait_for=(root.record_event(),))
                events.append(done)
                root.wait_event(done)
                snapshots.append((state.clone(), dst.clone()))
            plan.reset()
            assert all(event.query() for event in events)
            assert g.pool() is pool and not plan.dependencies
            g.reset()
        root.synchronize()
        return snapshots, len(events)


def nvidia(inputs):
    flag, src, other, state, dst = inputs
    cuda = torch.cuda
    root, first, second = [cuda.Stream() for _ in range(3)]
    g, pool = cuda.CUDAGraph(), cuda.graph_pool_handle()
    default = cuda.current_stream()
    snapshots, events = [], []
    for bias in (2, -3):

        def body():
            first.wait_stream(root)
            with cuda.stream(first):
                torch.where(flag, src, other, out=state)
            second.wait_stream(first)
            with cuda.stream(second):
                state.add_(bias)
            root.wait_stream(second)
            dst[2:24].copy_(state[3:25])
            first.wait_stream(root)
            with cuda.stream(first):
                state[16:].zero_()
            root.wait_stream(first)

        root.wait_stream(default)
        with cuda.stream(root):
            for _ in range(3):
                body()
        default.wait_stream(root)
        with cuda.graph(g, pool=pool, stream=root):
            body()
        for i in range(24):
            prepare(inputs, i)
            g.replay()
            events.append(default.record_event())
            snapshots.append((state.clone(), dst.clone()))
        default.synchronize()
        assert all(event.query() for event in events)
        g.reset()
    return snapshots, len(events)


def prepare(inputs, i):
    flag, src, other, _, _ = inputs
    flag.fill_(bool(i % 2))
    src.add_(1)
    other.sub_(2)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device", choices=("mps", "cuda"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--compare", type=Path)
    args = parser.parse_args()
    if not __debug__ or (
        args.device == "mps" and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") != "0"
    ):
        parser.error("Run with assertions and disable implicit MPS fallback")
    src = torch.arange(32, dtype=torch.float32, device=args.device)
    inputs = (
        torch.tensor(True, device=args.device),
        src,
        -src,
        torch.zeros_like(src),
        torch.full_like(src, -99),
    )
    pointers = [t.data_ptr() for t in inputs]
    snapshots, completed = (metal if args.device == "mps" else nvidia)(inputs)
    assert pointers == [t.data_ptr() for t in inputs] and len(snapshots) == 48
    digests = []
    for k, (state, dst) in enumerate(snapshots):
        row = [
            (i + k + 1 if k % 2 else -i - 2 * (k + 1)) + (2 if k < 24 else -3)
            for i in range(32)
        ]
        values = state.cpu().tolist() + dst.cpu().tolist()
        assert values == row[:16] + [0] * 16 + [-99] * 2 + row[3:25] + [-99] * 8
        digests.append(hashlib.sha256(struct.pack("<64f", *values)).hexdigest())
    result = dict(
        schema="ordered-reset-v1",
        device=args.device,
        torch=torch.__version__,
        hardware=torch.cuda.get_device_name()
        if args.device == "cuda"
        else torch.backends.mps.get_name(),
        torch_revision=torch.version.git_version,
        stable_bindings=True,
        queues=3,
        completed_events=completed,
        reset_after=[24, 48],
        replay_sha256=digests,
    )
    if args.compare:
        ref = json.loads(args.compare.read_bytes())
        assert {ref["device"], args.device} == {"cuda", "mps"}
        for key in (
            "schema",
            "stable_bindings",
            "queues",
            "completed_events",
            "reset_after",
            "replay_sha256",
        ):
            assert ref[key] == result[key], key
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
