"""Two staged ranks. Run rank 0 on MPS with a trusted command for rank 1."""

import json
import os
from pathlib import Path
import sys
import time

import torch
from metalport.staged_pair import Pair, Responder, OPS


def data(i, rank, device):
    rows = (2, 8, 64, 120)[i // len(OPS) % 4]
    cols = (1, 9, 33, 100)[i // len(OPS) % 4]
    a = (
        torch.arange(rows * cols, device=device, dtype=torch.float32)
        .reshape(cols, rows)
        .T
    )
    a.mul_(rank + 1).add_(i * 5 - 31 * rank)
    if i >= 40:
        # Alternate types without reconnecting. Keep both sums well within
        # FP16 range, including the largest strided payload.
        dtype = torch.float16 if (i + i // 40) % 2 else torch.bfloat16
        out = a.mul_(0.125).to(dtype)
        if OPS[i % len(OPS)] == "send_recv":
            # Check signed zero and subnormals without relying on device casts.
            tiny = torch.tensor([-32768, 1, -32767, 0], dtype=torch.int16)
            out[0, 0] = tiny[2 * rank:2 * rank + 1].view(dtype).to(device)[0]
            out[1, 0] = tiny[2 * rank + 1:2 * rank + 2].view(dtype).to(device)[0]
        return out
    return a


def expected(i, rank):
    x = data(i, 0, "cpu")
    y = data(i, 1, "cpu")
    return (
        (y if i // 5 % 2 else x),
        x + y,
        torch.stack([x, y]),
        (x + y).chunk(2)[rank],
        x if rank else y,
    )[i % 5]


def step(pair, i, rank, device):
    x = data(i, rank, device)
    before = x.cpu().clone()
    op = OPS[i % 5]
    answer = pair.run(op, x, root=(i // 5) % 2 if op == "broadcast" else 0)
    assert torch.equal(x.cpu(), before) and answer.device.type == device
    x.fill_(0)
    reference = expected(i, rank)
    assert answer.dtype == reference.dtype and torch.equal(answer.cpu(), reference)
    if i >= 40 and op == "send_recv":
        assert torch.equal(answer.cpu().view(torch.int16), reference.view(torch.int16))
    return x.numel()


ERRORS = {
    "wrong_op": ValueError,
    "wrong_root": ValueError,
    "wrong_shape": ValueError,
    "stall": TimeoutError,
    "disconnect": EOFError,
    "dropped_ack": EOFError,
    "wrong_digest": ValueError,
}


def peer(mode, device):
    p = Responder(sys.stdin.buffer, sys.stdout.buffer)
    if device == "cuda":
        assert torch.cuda.is_available()
    else:
        assert device == "mps" and torch.backends.mps.is_available()
        assert os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] == "0"
    for i in range(2 if mode in ERRORS else 120 if mode == "mixed" else 40):
        step(p, i, 1, device)
    if mode in ("healthy", "mixed"):
        return
    x = data(0, 1, device)
    if mode == "stall":
        time.sleep(0.5)
        return
    if mode == "disconnect":
        return
    if mode in ("dropped_ack", "wrong_digest"):
        # Simulate a worker that fails after receiving the payload.
        from metalport.peer import pack
        from metalport.staged_pair import _check

        p._read("prepare", "spec", "input")
        p._reply(
            dict(
                input=pack(x),
                digest=_check(data(0, 0, device)) if mode == "dropped_ack" else "stale",
            )
        )
        if mode == "dropped_ack":
            p._read("ack", "digest")
        return
    try:
        p.run(
            "all_reduce" if mode == "wrong_op" else "broadcast",
            x.T if mode == "wrong_shape" else x,
            root=int(mode == "wrong_root"),
        )
    except ValueError as exc:
        assert str(exc) == "Peer contract mismatch"
    else:
        raise AssertionError("Mismatched operation accepted")


def controller(path, device, command, *, mixed=False):
    assert os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] == "0"
    assert device in ("mps", "cuda") and command
    rows = []
    for mode in (*ERRORS, "mixed" if mixed else "healthy"):
        pair = Pair([*command, device, mode], timeout=30)
        try:
            n = 2 if mode in ERRORS else 120 if mode == "mixed" else 40
            sizes = [step(pair, i, 0, "mps") for i in range(n)]
            if mode in ERRORS:
                x = data(0, 0, "mps")
                old = x.clone()
                if mode == "stall":
                    pair.link.timeout = 0.15
                started = time.monotonic()
                try:
                    pair.run("broadcast", x)
                except ERRORS[mode] as exc:
                    reason = type(exc).__name__
                else:
                    raise AssertionError(mode)
                assert time.monotonic() - started < 10 and torch.equal(x, old)
                assert pair.link.p.poll() is not None and pair.link.state == "closed"
                try:
                    pair.run("broadcast", x)
                except RuntimeError:
                    pass
                else:
                    raise AssertionError("stale channel")
            else:
                assert pair.close() == 0
                reason = None
            rows.append(
                dict(
                    mode=mode,
                    completed=n,
                    maximum=max(sizes),
                    wire_bytes=pair.link.size,
                    rejection=reason,
                )
            )
            print(mode, n, reason, flush=True)
        finally:
            if pair.link.state != "closed":
                pair.link.abort()
    Path(path).write_text(
        json.dumps(
            dict(
                torch=torch.__version__,
                controller="mps",
                responder=device,
                host_staged=True,
                rows=rows,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Checks required")
    with torch.inference_mode():
        if sys.argv[1] == "peer":
            peer(sys.argv[3], sys.argv[2])
        else:
            controller(sys.argv[1], sys.argv[2], sys.argv[3:],
                       mixed=os.environ.get("METALPORT_TEST_MIXED_RANKS") == "1")
