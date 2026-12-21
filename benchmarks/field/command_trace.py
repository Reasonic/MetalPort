"""Generate comparable output fingerprints for an explicit fork/join replay."""

import argparse
import hashlib
import json
from pathlib import Path
import struct

import torch


def metal(src, x, dst):
    import metalport
    from metalport.graph import capture_with_backend
    from metalport.graph_commands import CommandGraph

    with metalport.enable("mps", native_streams=True) as session:
        root = session.default_queue()
        left, right = session.new_stream(), session.new_stream()
        graph, y = capture_with_backend("aten", lambda t: t.square() + 1, x)
        plan = CommandGraph()
        plan.zero(x[16:], stream=left).copy(x[:16], src[:16], stream=right)
        plan.launch(graph, stream=root).copy(dst, y, stream=left)
        assert plan.dependencies == ((), (), (0, 1), (2,))
        snapshots = []
        for i in range(24):
            src.fill_(i)
            root.wait_event(plan.replay(wait_for=(root.record_event(),)))
            snapshots.append(dst.clone())
        plan.reset()
        graph.reset()
        root.synchronize()
        return snapshots


def nvidia(src, x, dst):
    cuda = torch.cuda
    root, left, right = [cuda.Stream() for _ in range(3)]
    graph = cuda.CUDAGraph()
    root.wait_stream(cuda.current_stream())

    def body():
        left.wait_stream(root)
        right.wait_stream(root)
        with cuda.stream(left):
            x[16:].zero_()
        with cuda.stream(right):
            x[:16].copy_(src[:16])
        root.wait_stream(left)
        root.wait_stream(right)
        y = x.square() + 1
        left.wait_stream(root)
        with cuda.stream(left):
            dst.copy_(y)
        root.wait_stream(left)
        return y

    with cuda.stream(root):
        for _ in range(3):
            body()
    with cuda.graph(graph, stream=root):
        intermediate = body()
    snapshots = []
    for i in range(24):
        src.fill_(i)
        graph.replay()
        snapshots.append(dst.clone())
    cuda.synchronize()
    graph.reset()
    del intermediate
    return snapshots


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device", choices=("mps", "cuda"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--compare", type=Path)
    args = parser.parse_args()
    buffers = [torch.zeros(32, device=args.device) for _ in range(3)]
    snapshots = (metal if args.device == "mps" else nvidia)(*buffers)
    digests = []
    for i, s in enumerate(snapshots):
        values = s.cpu().tolist()
        assert values == [i * i + 1] * 16 + [1] * 16
        digests.append(hashlib.sha256(struct.pack("<32f", *values)).hexdigest())
    result = dict(device=args.device, torch=torch.__version__, replay_sha256=digests)
    if args.compare:
        ref = json.loads(args.compare.read_bytes())
        assert ref["device"] != args.device and digests == ref["replay_sha256"]
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
