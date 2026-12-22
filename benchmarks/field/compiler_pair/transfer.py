"""Separate challenge set. Run original SwiGLU wrappers including in-place gradients."""

import ast
from contextlib import contextmanager
import importlib
import json
import os
from pathlib import Path
import sys
import tempfile
import numpy as np
import torch
from panel import D, source, sha, check, fingerprint
from cuda_panel import compile_kernel

LOCK = json.loads(Path(__file__).with_name("transfer.json").read_bytes())


@contextmanager
def wrappers(raw, device):
    (end,) = [
        node.end_lineno
        for node in ast.parse(raw).body
        if isinstance(node, ast.FunctionDef) and node.name == "swiglu_backward"
    ]
    with tempfile.TemporaryDirectory() as td:
        name = "transfer_swiglu"
        (Path(td) / (name + ".py")).write_text("\n".join(raw.splitlines()[:end]) + "\n")
        sys.path.insert(0, td)
        try:
            if device == "cuda":
                yield importlib.import_module(name)
            else:
                import metalport
                from metalport.compiler import use_compiler

                with (
                    use_compiler(triton_blocks=True),
                    metalport.enable("mps", root=Path(td)) as state,
                ):
                    yield importlib.import_module(name)
                    assert state.counts.get("compiler/triton_blocks_mps") == 8
        finally:
            sys.modules.pop(name, None)
            sys.path.remove(td)


def sample(name, step):
    rng = np.random.default_rng(int(sha((name + str(step)).encode())[:8], 16))
    b, t, c = [(1, 3, 7), (2, 4, 32), (3, 13, 63), (1, 65, 129)][step]
    shape = (b, t, c)
    n = b * t * c

    def x(*dims):
        return rng.integers(-256, 257, dims, dtype=np.int32).astype(np.float32) / 128

    out = np.full(shape, -91, np.float32)
    a, v, g = x(*shape), x(*shape), x(*shape)
    launch = (((n + 31) // 32,), (32,), 0)
    z = a.astype(float)
    if name.startswith("_swiglu"):
        s = 1 / (1 + np.exp(-z))
        if "forward" in name:
            return None, [a, v, out], {2: z * s * v}
        return (
            None,
            [g, a, v],
            {1: g * v.astype(float) * s * (1 + z * (1 - s)), 2: g * z * s},
        )
    if name.startswith("gelu"):
        k = np.sqrt(2 / np.pi)
        q = np.tanh(k * (z + 0.044715 * z**3))
        if "forward" in name:
            return launch, [out, a, n], {0: 0.5 * z * (1 + q)}
        return (
            launch,
            [out, a, g, n],
            {0: 0.5 * g * ((1 + q) + z * (1 - q * q) * k * (1 + 3 * 0.044715 * z * z))},
        )
    if name.startswith("encoder"):
        ids = rng.integers(0, 17, (b, t), dtype=np.int32)
        w, p = x(17, c), x(t, c)
        return (
            (((b * t + 31) // 32,), (32,), 0),
            [out, ids, w, p, b, t, c],
            {0: w[ids].astype(float) + p},
        )
    if name.startswith("residual"):
        return launch, [out, a, v, n], {0: z + v}
    assert name.startswith("matmul_backward_bias")
    bias = x(c)
    return ((c,), (32,), 128), [bias, a, b, t, c], {0: bias + z.sum((0, 1))}


@torch.inference_mode()
def run(device, dest):
    cuda = device == "cuda"
    if not cuda:
        assert device == "mps" and os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] == "0"
    path = D / "transfer.npz"
    refs = {} if cuda else np.load(path, allow_pickle=False)
    rows = []

    def execute(name, fn):
        for step in range(4):
            key = name + str(step)
            launch, args, expected = sample(name, step)
            if cuda:
                refs[key] = fingerprint(args)
            else:
                assert refs[key].item() == fingerprint(args)
            if launch is None:
                gpu = [torch.from_numpy(v).to(device) for v in args]
                if "forward" in name:
                    aa, bb, gpu[2] = fn.swiglu_forward(*gpu[:2])
                    assert (
                        aa.data_ptr() == gpu[0].data_ptr()
                        and bb.data_ptr() == gpu[1].data_ptr()
                    )
                else:
                    da, db = fn.swiglu_backward(gpu[1], gpu[2], gpu[0])
                    assert (
                        da.data_ptr() == gpu[1].data_ptr()
                        and db.data_ptr() == gpu[2].data_ptr()
                    )
                got = [v.cpu().numpy() for v in gpu]
            else:
                got = fn(launch, args)
            rows.append(
                dict(
                    name=name,
                    step=step,
                    **check(args, got, expected, refs, key, device),
                )
            )
        print(name, flush=True)

    for file, spec in LOCK.items():
        raw = source(file, lock=LOCK)
        if file.endswith(".py"):
            with wrappers(raw, device) as mod:
                for name in spec["entries"]:
                    execute(name, mod)
        else:
            for name in spec["entries"]:
                execute(name, compile_kernel(raw, name, device))
    if cuda:
        np.savez_compressed(path, **refs)
    Path(dest).write_text(
        json.dumps(dict(torch=torch.__version__, device=device, rows=rows), indent=1)
        + "\n"
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError
    if sys.argv[1:] == ["fetch"]:
        for file in LOCK:
            source(file, True, LOCK)
    else:
        run(*sys.argv[1:])
