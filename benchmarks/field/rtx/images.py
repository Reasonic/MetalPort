"""Exercise the same raw bytes, guarded launches and isolated trap on each backend."""

from contextlib import ExitStack
import gc
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import torch


def sha(data):
    return hashlib.sha256(data).hexdigest()


def run(cp, path):
    rows = []
    rng = np.random.default_rng(98)
    for bits in (32, 64):
        x = rng.integers(0, 2**bits, size=64, dtype=f"u{bits // 8}")
        for op in ("brev", "clz", "popc"):
            expected = [
                dict(
                    popc=int(v).bit_count(),
                    clz=bits - int(v).bit_length(),
                    brev=int(f"{int(v):0{bits}b}"[::-1], 2),
                )[op]
                for v in x
            ]
            dtype = x.dtype if op == "brev" else np.uint32
            for suffix in ("ptx", "cubin", "fatbin"):
                image = path / f"{op}{bits}.{suffix}"
                fn = cp.RawModule(path=str(image)).get_function("unary")
                for n in (0, 1, 17, 32, 63, 64):
                    src = cp.asarray(x)
                    buf = np.full(69, 0x13579BDF, dtype=dtype)
                    dst = cp.asarray(buf)
                    fn((1,), (64,), (src, dst, np.int32(n)))
                    buf[:n] = expected[:n]
                    actual = cp.asnumpy(dst)
                    np.testing.assert_array_equal(actual, buf)
                    np.testing.assert_array_equal(cp.asnumpy(src), x)
                    rows.append(
                        [image.name, n, sha(image.read_bytes()), sha(actual.tobytes())]
                    )
    for suffix in ("ptx", "cubin"):
        image = path / ("linked." + suffix)
        m = cp.RawModule(path=str(image))
        for name, sign in (("first", 1), ("second", -1)):
            fn = m.get_function(name)
            for n in (1, 16, 32, 64):
                src = np.arange(n, dtype=np.int32)
                buf = np.full(n + 4, -90, np.int32)
                dst = cp.asarray(buf)
                fn((1,), (n,), (cp.asarray(src), np.int32(7), dst), shared_mem=n * 4)
                buf[:n] = src + 13 + sign * 7
                actual = cp.asnumpy(dst)
                np.testing.assert_array_equal(actual, buf)
                rows.append(
                    [
                        image.name + ":" + name,
                        n,
                        sha(image.read_bytes()),
                        sha(actual.tobytes()),
                    ]
                )
    return rows


def interop(cp, path, device):
    stream = cp.cuda.Stream(non_blocking=True)
    with stream:
        x = cp.asarray(np.arange(32, dtype=np.int32))
        y = cp.asarray(np.full(32, -1, np.int32))
    borrowed = cp.cuda.ExternalStream(stream.ptr)
    with borrowed:
        assert cp.cuda.get_current_stream().ptr == stream.ptr
        attr = cp.cuda.runtime.pointerGetAttributes(x.data.ptr)
        assert attr.device == 0
        if device == "cuda":
            assert attr.devicePointer == x.data.ptr
            fields = dict(
                memory_type=int(attr.type), host_pointer=bool(attr.hostPointer)
            )
        else:
            from metalport.runtime import Unsupported

            assert attr.devicePointer.tensor is x._value

            def rejected(fn):
                try:
                    fn()
                except Unsupported:
                    return
                raise AssertionError("foreign value accepted")

            rejected(lambda: attr.hostPointer)
            rejected(lambda: attr.type)
            rejected(lambda: cp.cuda.runtime.pointerGetAttributes(x._value.data_ptr()))
            rejected(lambda: cp.cuda.ExternalStream(x._value.data_ptr()))
            fields = dict(rejected_foreign=True)
    del borrowed
    gc.collect()
    errors = {}
    with stream:
        module = cp.RawModule(path=str(path / "popc32.cubin"))
        fn = module.get_function("unary")
        for what, operation in [
            ("symbol", lambda: module.get_function("missing")),
            ("block", lambda: fn((1,), (1025,), (x, y, np.int32(32)))),
        ]:
            try:
                operation()
                stream.synchronize()
            except Exception as error:
                if device == "mps":
                    assert isinstance(error, Unsupported), repr(error)
                else:
                    assert type(error).__name__ in (
                        "CUDADriverError",
                        "CUDARuntimeError",
                    ), repr(error)
                errors[what] = [type(error).__name__, getattr(error, "status", None)]
            else:
                raise AssertionError("invalid launch accepted")
        assert np.all(cp.asnumpy(y) == -1)
        fn((1,), (32,), (x, y, np.int32(32)))
    stream.synchronize()
    np.testing.assert_array_equal(cp.asnumpy(y), [i.bit_count() for i in range(32)])
    return dict(
        device=attr.device,
        owner_after_release=True,
        unchanged_after_error=True,
        errors=errors,
        **fields,
    )


def fault(cp, device, p):
    fn = cp.RawModule(path=str(p)).get_function("verify")
    y = cp.asarray(np.array([-2], dtype=np.int32))
    fn((1,), (1,), (y, np.int32(1)))
    assert cp.asnumpy(y)[0] == 42
    try:
        fn((1,), (1,), (y, np.int32(0)))
        cp.cuda.get_current_stream().synchronize()
    except Exception as exc:
        if device == "cuda":
            assert getattr(exc, "status", None) in (700, 710, 715, 719), repr(exc)
        else:
            from metalport.runtime import Unsupported

            assert isinstance(exc, Unsupported) and cp.asnumpy(y)[0] == 42
        return dict(
            error=type(exc).__name__,
            status=getattr(exc, "status", None),
            image=sha(p.read_bytes()),
        )
    raise AssertionError("Device trap did not fire")


@torch.inference_mode()
def main():
    device, case, out = sys.argv[1:]
    path = Path(".cache/rtx/img")
    with ExitStack() as stack:
        if device == "cuda":
            import cupy as cp
        else:
            import metalport
            from metalport.compiler import use_compiler
            from metalport import cupy_ops as cp

            stack.enter_context(use_compiler())
            state = stack.enter_context(metalport.enable("mps", native_streams=True))
        if case == "fault":
            data = fault(cp, device, Path(__file__).with_name("fault.ptx"))
        elif case in ("fault.cubin", "fault.fatbin"):
            data = fault(cp, device, path / case)
        elif case == "interop":
            data = interop(cp, path, device)
        elif case == "images":
            data = dict(rows=run(cp, path))
        else:
            raise ValueError(case)
        if device == "mps":
            data["calls"] = dict(state.counts)
        data["version"] = cp.__version__ if device == "cuda" else torch.__version__
        print(case, len(data.get("rows", [])), data.get("errors", data.get("status")))
        Path(out).write_text(json.dumps(data, indent=1) + "\n")


if __name__ == "__main__":
    main()
