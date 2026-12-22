"""Two physical ranks, explicit host staging and one outstanding operation.

Run on the M5 with a trusted command for a CUDA or MPS peer. An M5/CUDA
run is a transport control. U15.3 requires a second physical Apple GPU.
"""

import hashlib
import json
from pathlib import Path
import subprocess
import sys

import torch
from metalport.peer import Link, pack, unpack

OPS = ("broadcast", "all_reduce", "all_gather", "reduce_scatter", "send_recv")
SHAPE = (3, 4)


def host(device):
    return dict(
        device=device,
        hardware=torch.cuda.get_device_name()
        if device == "cuda"
        else subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip(),
        torch=torch.__version__,
    )


def sync(device):
    (torch.cuda if device == "cuda" else torch.mps).synchronize()


def params(i):
    op = OPS[i % len(OPS)]
    return dict(
        operation=op,
        root=1,
        reduction="sum",
        tag=29,
        shape=[6 if op == "reduce_scatter" else 3, 4],
    )


def restore(buf, rank, i):
    x = torch.arange(12, device=buf.device, dtype=torch.float32).reshape(SHAPE)
    x.add_(17 * rank + 32 * (i // len(OPS)))
    buf[:3].copy_(x)
    buf[3:].copy_(x + 1)
    return buf[: params(i)["shape"][0]]


def combine(op, a, b, rank):
    x, y = (a, b) if rank == 0 else (b, a)
    if op == "broadcast":
        return a.copy_(y) if not rank else a
    if op == "all_reduce":
        return a.add_(b)
    if op == "all_gather":
        return torch.stack((x, y))
    if op == "reduce_scatter":
        return (x + y).chunk(2)[rank]
    if op == "send_recv":
        return b
    raise ValueError(op)


def peer(device):
    buf = torch.empty((6, 4), device=device)
    pos = 0
    tag = None
    for seq, line in enumerate(sys.stdin.buffer):
        assert len(line) <= 4096
        req = json.loads(line)
        if tag is None:
            tag = req["tag"]
        assert (tag, seq) == (req["tag"], req["seq"])
        if seq == 0:
            assert req["op"] == "open"
            reply = host(device)
        elif req["op"] == "close":
            reply = pos
        elif req["op"] == "ack":
            assert pos % 2 == 1
            assert req["result"] == pack(solution(pos // 2, 0))
            reply = True
            pos += 1
        else:
            assert pos % 2 == 0
            i = pos // 2
            op = OPS[i % len(OPS)]
            if req["op"] != op or req["contract"] != params(i):
                reply = False
            else:
                b = unpack(req["input"], params(i)["shape"], device)
                a = restore(buf, 1, i)
                before = pack(a)
                result = combine(op, a, b, 1)
                sync(device)
                assert torch.equal(result.cpu(), solution(i, 1))
                reply = [before, pack(result)]
                pos += 1
        print(json.dumps(dict(tag=tag, seq=seq, value=reply)), flush=True)


def solution(i, rank):
    x = torch.arange(12, dtype=torch.float32).reshape(SHAPE) + 32 * (i // len(OPS))
    return [
        x + 17,
        x * 2 + 17,
        torch.stack([x, x + 17]),
        x * 2 + 17 + 2 * rank,
        x + 17 * (1 - rank),
    ][i % len(OPS)]


def controller(out, command):
    link = Link(command)
    try:
        link.send("open")
        remote = link.read()
        local = host("mps")
        buf = torch.empty((6, 4), device="mps")
        rows = []
        for i in range(200):
            spec = params(i)
            op = spec["operation"]
            a = restore(buf, 0, i)
            data = pack(a)
            if i < len(OPS):
                key = ("root", "reduction", "operation", "shape", "tag")[i]
                link.send(op, contract={**spec, key: None}, input=data)
                assert link.read() is False and pack(a) == data
            link.send(op, contract=spec, input=data)
            received, remote_result = link.read()
            b = unpack(received, spec["shape"], "mps")
            result = combine(op, a, b, 0)
            sync("mps")
            assert torch.equal(result.cpu(), solution(i, 0))
            assert remote_result == pack(solution(i, 1))
            encoded = pack(result)
            link.send("ack", result=encoded)
            assert link.read() is True
            rows.append(
                [op, hashlib.sha256((encoded + remote_result).encode()).hexdigest()]
            )
            # Only now may either rank recycle input storage.
            buf.fill_(-1234)
        link.send("close")
        assert link.read() == 400
        report = dict(
            workers=[local, remote],
            rows=rows,
            preflight_rejections=5,
            host_staged=True,
            wire_bytes=link.size,
        )
    finally:
        code = link.close()
    assert code == 0
    Path(out).write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    with torch.inference_mode():
        if sys.argv[1] == "peer":
            peer(sys.argv[2])
        elif sys.argv[1] == "controller":
            controller(sys.argv[2], sys.argv[3:])
        else:
            raise ValueError("Expected controller or peer")
