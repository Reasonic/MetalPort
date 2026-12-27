"""Two-device FP32, FP16 and BF16 collectives over an ordered host channel.

Both ranks provide the operation and the local input independently. A caller
owns its input and receives a fresh result only after both sides checked the
other result. This synchronous protocol makes no distributed commit guarantee.
"""

import hashlib
import json

import torch

from .peer import Link, _packet, pack, unpack

OPS = ("broadcast", "all_reduce", "all_gather", "reduce_scatter", "send_recv")


def _spec(op, x, root):
    if (
        type(op) is not str
        or op not in OPS
        or type(root) is not int
        or root not in (0, 1)
        or (op != "broadcast" and root)
    ):
        raise ValueError("Invalid two-rank operation or broadcast root")
    if (
        type(x) is not torch.Tensor
        or x.dtype not in (torch.float32, torch.float16, torch.bfloat16)
        or x.requires_grad
        or x.layout != torch.strided
        or x.ndim < 1
        or x.ndim > 8
        or not 0 < x.numel() <= 12000
        or (op == "reduce_scatter" and x.size(0) % 2)
    ):
        raise ValueError("Expected a bounded floating tensor with a valid split")
    # Keep the original FP32 contract. A peer must explicitly agree to any
    # narrower arithmetic before either rank interprets the payload.
    spec = [op, list(x.shape), root]
    if x.dtype != torch.float32:
        spec.append(str(x.dtype))
    return spec


def _pack(x):
    # Widen on the host so GPU arithmetic cannot flush tiny BF16 values.
    return pack(x.detach().cpu().float())


def _unpack(data, like):
    # Finite FP16/BF16 values are exactly representable on the FP32 wire.
    # Reject malformed values instead of silently rounding a peer's input.
    x = unpack(data, list(like.shape), "cpu")
    if like.dtype == torch.float32:
        return x.to(like.device)
    narrow = x.to(like.dtype)
    if not torch.equal(x.view(torch.int32), narrow.float().view(torch.int32)):
        raise ValueError("Peer input outside agreed precision")
    return narrow.to(like.device)


def _outputs(spec, a, b):
    op, _, root = spec[:3]
    if op == "broadcast":
        return ((a, b)[root],) * 2
    if op == "all_reduce":
        return (a + b,) * 2
    if op == "all_gather":
        return (torch.stack((a, b)),) * 2
    if op == "reduce_scatter":
        return (a + b).chunk(2)
    if op == "send_recv":
        return b, a
    raise ValueError("Unknown collective")


def _check(t):
    data = t.detach().contiguous().cpu().float().numpy().astype("<f4")
    import numpy as np

    if not np.isfinite(data).all():
        raise ValueError("Nonfinite collective")
    return hashlib.sha256(data.tobytes()).hexdigest()


def _wire(obj):
    return json.dumps(obj, allow_nan=False, separators=(",", ":"))


class Pair:
    """Rank 0. Use a fresh channel after any failure during exchange."""

    def __init__(self, command, timeout=20):
        self.link = Link(command, timeout, frame_bytes=65536)

    @torch.no_grad()
    def run(self, op, x, *, root=0):
        spec = _spec(op, x, root)
        a = x.contiguous().clone()
        _check(a)
        try:
            self.link.send("prepare", spec=spec, input=_pack(a))
            result = self.link.read()
            if type(result) is not dict or set(result) != {"input", "digest"}:
                raise ValueError("Peer contract mismatch")
            b = _unpack(result["input"], a)
            left, right = _outputs(spec, a, b)
            if result["digest"] != _check(right):
                raise ValueError("Peer result mismatch")
            self.link.send("ack", digest=_check(left))
            if self.link.read() is not True:
                raise ValueError("Peer did not acknowledge")
            return left
        except BaseException:
            self.link.abort()
            raise

    def close(self):
        return self.link.close()


class Responder:
    """Rank 1. Streams are binary pipes owned by the caller."""

    def __init__(self, reader, writer):
        self.reader = reader
        self.writer = writer
        self.tag = None
        self.seq = 0
        self.failed = False

    def _read(self, op, *keys):
        line = self.reader.readline(65537)
        if not line:
            raise EOFError("Controller exited")
        if len(line) > 65536 or not line.endswith(b"\n"):
            raise ValueError("Invalid controller frame")
        msg = _packet(line)
        if (
            type(msg) is not dict
            or set(msg) != {"op", "tag", "seq", *keys}
            or msg["op"] != op
            or type(msg["seq"]) is not int
            or msg["seq"] != self.seq
            or type(msg["tag"]) is not str
            or len(msg["tag"]) != 32
            or self.tag is not None
            and self.tag != msg["tag"]
        ):
            raise ValueError("Stale or invalid controller frame")
        self.tag = msg["tag"]
        return msg

    def _reply(self, value):
        payload = (_wire(dict(tag=self.tag, seq=self.seq, value=value)) + "\n").encode()
        if len(payload) > 65536:
            raise ValueError("Oversize reply")
        view = memoryview(payload)
        while view:
            size = self.writer.write(view)
            if not size:
                raise EOFError("Reply interrupted")
            view = view[size:]
        self.writer.flush()
        self.seq += 1

    @torch.no_grad()
    def run(self, op, x, *, root=0):
        if self.failed:
            raise RuntimeError("Peer channel discarded")
        self.failed = True
        spec = _spec(op, x, root)
        msg = self._read("prepare", "spec", "input")
        if _wire(msg["spec"]) != _wire(spec):
            self._reply(False)
            raise ValueError("Peer contract mismatch")
        b = x.contiguous().clone()
        _check(b)
        a = _unpack(msg["input"], b)
        left, right = _outputs(spec, a, b)
        self._reply(dict(input=_pack(b), digest=_check(right)))
        if self._read("ack", "digest")["digest"] != _check(left):
            self._reply(False)
            raise ValueError("Peer result mismatch")
        self._reply(True)
        self.failed = False
        return right
