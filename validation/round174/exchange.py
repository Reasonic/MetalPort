"""Control lifetime, offset aliasing, DLPack copy and stream identity."""

from pathlib import Path
from common import setup, step, gpu, check
import torch
from metalport.runtime import Unsupported


class Producer:
    def __init__(self, x):
        self.t = x
        self.calls = 0

    def __dlpack_device__(self):
        return self.t.__dlpack_device__()

    def __dlpack__(self):
        self.calls += 1
        torch.mps.synchronize()
        return self.t.__dlpack__()


def reject(fn, *args):
    try:
        fn(*args)
    except Unsupported:
        return
    raise AssertionError("Unverified input accepted")


path = Path(__file__).resolve().parent / "callers"
with setup(path) as state:
    import bridge as api

    cp = api.cp
    for r, topic in enumerate(
        (
            "shared DLPack storage",
            "DLPack copy isolation",
            "offset buffer ownership",
            "borrowed PyTorch stream",
        ),
        191,
    ):
        with step(state, r, topic, "U04") as rows:
            for n in (1, 65, 1025):
                host = torch.arange(n, dtype=torch.float32)
                x = gpu(host)
                if r <= 192:
                    producer = Producer(x)
                    a = cp.from_dlpack(producer, copy=r == 192)
                    assert producer.calls == 1
                    del producer
                    x.add_(2)
                    expected = host + 2 if r == 191 else host
                    y = cp.empty_like(a)
                    api.invoke(a, y)
                    errors = [check(torch.from_dlpack(y), expected * 2 + 1, 0, 0)]
                    a[0] = 33
                    errors.append(
                        check(x[:1], torch.tensor([33.0 if r == 191 else 2.0]), 0, 0)
                    )
                    bad = Producer(host)
                    reject(cp.from_dlpack, bad)
                    assert not bad.calls
                elif r == 193:
                    base = cp.zeros(2 * n + 3, dtype=cp.float32)
                    base[1 : 1 + n] = cp.asarray(x)
                    api.invoke(base[1 : 1 + n], base[n + 2 : -1], ptr=True)
                    reject(api.invoke, base[1 : 1 + n], base[1 : 1 + n], None, True)
                    ref = torch.zeros(2 * n + 3)
                    ref[1 : 1 + n] = host
                    ref[n + 2 : -1] = host * 2 + 1
                    errors = [check(torch.from_dlpack(base), ref, 0, 0)]
                    saved = base.data.ptr
                else:
                    stream = api.borrow()
                    assert (
                        api.default() is stream
                        and cp.cuda.ExternalStream(stream.ptr) is stream
                    )
                    reject(cp.cuda.ExternalStream, 1)
                    reject(cp.cuda.ExternalStream, stream.ptr, 2)
                    y = cp.empty_like(cp.asarray(x))
                    with stream:
                        api.invoke(cp.asarray(x), y, stream, True)
                    marker = stream.record()
                    stream.synchronize()
                    assert marker.done
                    del marker
                    reject(lambda: stream.done)
                    errors = [check(torch.from_dlpack(y), host * 2 + 1, 0, 0)]
                rows.append(dict(n=n, errors=errors))
with setup(path):
    reject(lambda: saved.ptr)
    reject(lambda: stream.ptr)
