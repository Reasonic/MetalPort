"""Opt-in queue borrowing across two distinct native MPS streams."""

import sys
from pathlib import Path
import metalport
import torch
from metalport.compiler import use_compiler
from common import gpu, check, step, mode

path = Path(__file__).resolve().parent / "callers"
sys.path.insert(0, str(path))
with (
    use_compiler(),
    metalport.enable("mps", root=path, placement=mode, native_streams=True) as state,
    torch.inference_mode(),
):
    import bridge as api

    cp = api.cp
    main = api.default()
    a, b = [cp.cuda.Stream(non_blocking=True) for _ in range(2)]
    assert a.ptr is not b.ptr
    for r, topic in [
        (195, "native stream handoff"),
        (196, "explicit launch and event ordering"),
    ]:
        with step(state, r, topic, "U04") as rows:
            for n in (7, 257, 4113):
                x = torch.arange(n, dtype=torch.float32)
                v = cp.asarray(gpu(x))
                tmp = cp.empty_like(v)
                y = cp.empty_like(v)
                a.wait_event(main.record())
                with a:
                    borrowed = api.borrow()
                    assert borrowed is a
                    api.invoke(v, tmp, borrowed, True)
                    ready = borrowed.record()
                assert api.borrow() is main
                b.wait_event(ready)
                if r == 195:
                    with b:
                        api.invoke(tmp, y, api.borrow())
                else:
                    api.invoke(tmp, y, cp.cuda.ExternalStream(b.ptr), True)
                done = b.record()
                main.wait_event(done)
                errors = [check(torch.from_dlpack(y), 4 * x + 3, 0, 0)]
                done.synchronize()
                assert done.done
                rows.append(dict(n=n, errors=errors))
    assert state.counts["stream/native_wait"] >= 18
