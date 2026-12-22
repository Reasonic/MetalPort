"""Small FP32 host-staged messages over a caller-provided trusted POSIX process.

One outstanding request per channel. The launcher owns the authenticated
transport. No listener, object deserialization or device pointers are used.
"""

import base64
import json
import math
import os
import select
import subprocess
import time
import uuid


def pack(x):
    import torch

    if x.dtype != torch.float32 or x.numel() > 12000 or x.layout != torch.strided:
        raise ValueError("Expected a small float32 payload")
    return base64.b64encode(
        x.detach().cpu().contiguous().numpy().astype("<f4").tobytes()
    ).decode()


def unpack(data, shape, device):
    import numpy as np
    import torch

    if (
        not isinstance(data, str)
        or len(data) > 64000
        or any(type(i) is not int or i < 0 for i in shape)
    ):
        raise ValueError("Invalid staged tensor")
    raw = base64.b64decode(data, validate=True)
    if len(raw) != math.prod(shape) * 4:
        raise ValueError("Staged tensor size mismatch")
    a = np.frombuffer(raw, dtype="<f4").reshape(shape).copy()
    if not np.isfinite(a).all():
        raise ValueError("Nonfinite peer data")
    return torch.from_numpy(a).to(device)


def _packet(line):
    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("Duplicate peer field")
        return obj

    obj = json.loads(line, object_pairs_hook=unique)
    # This also rejects non-finite numbers produced by exponent overflow.
    json.dumps(obj, allow_nan=False)
    return obj


class Link:
    """Sequence-checked request/reply. An interrupted stream requires a new process."""

    def __init__(self, command, timeout=20, *, frame_bytes=4096):
        if (
            not isinstance(command, (tuple, list))
            or not command
            or type(frame_bytes) is not int
            or not 256 <= frame_bytes <= 65536
            or type(timeout) not in (int, float)
            or not math.isfinite(timeout)
            or timeout <= 0
        ):
            raise ValueError(
                "Expected a trusted argument list and finite positive timeout"
            )
        self.p = subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0
        )
        self.frame_bytes = frame_bytes
        os.set_blocking(self.p.stdin.fileno(), False)
        self.timeout = timeout
        self.seq = 0
        self.tag = uuid.uuid4().hex
        self.wait = 0
        self.size = 0
        self.state = "ready"

    def send(self, op, **data):
        if self.state != "ready":
            raise RuntimeError("Peer link is not ready")
        line = (
            json.dumps(dict(op=op, seq=self.seq, tag=self.tag, **data), allow_nan=False)
            + "\n"
        ).encode()
        if len(line) > self.frame_bytes:
            raise ValueError("Request too large")
        self.state = "failed"
        start = time.perf_counter()
        pending = memoryview(line)
        while pending:
            remaining = self.timeout - (time.perf_counter() - start)
            if (
                remaining <= 0
                or not select.select([], [self.p.stdin], [], remaining)[1]
            ):
                raise TimeoutError("Peer send")
            try:
                written = os.write(self.p.stdin.fileno(), pending)
            except BlockingIOError:
                continue
            if not written:
                raise EOFError("Incomplete send")
            self.size += written
            pending = pending[written:]
        self.wait += time.perf_counter() - start
        self.state = "waiting"

    def read(self):
        if self.state != "waiting":
            raise RuntimeError("No outstanding request")
        self.state = "failed"
        start = time.perf_counter()
        buf = bytearray()
        while not buf.endswith(b"\n"):
            remaining = self.timeout - (time.perf_counter() - start)
            if (
                remaining <= 0
                or not select.select([self.p.stdout], [], [], remaining)[0]
            ):
                raise TimeoutError("Peer reply")
            part = os.read(self.p.stdout.fileno(), 65536)
            if not part:
                raise EOFError("Peer disconnected")
            buf.extend(part)
            if len(buf) > 65536:
                raise ValueError("Oversized peer response")
        self.size += len(buf)
        self.wait += time.perf_counter() - start
        obj = _packet(buf)
        if (
            type(obj) is not dict
            or set(obj) != {"tag", "seq", "value"}
            or obj["tag"] != self.tag
            or type(obj["seq"]) is not int
            or obj["seq"] != self.seq
        ):
            raise ValueError("Stale or invalid peer response")
        self.seq += 1
        self.state = "ready"
        return obj["value"]

    def abort(self):
        """Discard the channel and reap a stalled local transport process."""
        self.state = "closed"
        self.p.stdin.close()
        if self.p.poll() is None:
            self.p.terminate()
        try:
            return self.p.wait(timeout=1)
        except subprocess.TimeoutExpired:
            self.p.kill()
            return self.p.wait()
        finally:
            self.p.stdout.close()

    def close(self):
        self.state = "closed"
        self.p.stdin.close()
        try:
            return self.p.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.p.kill()
            self.p.wait()
            raise
        finally:
            self.p.stdout.close()
