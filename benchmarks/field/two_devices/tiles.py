"""Compare two fixed upstream device functions and a checked tail workload."""

import ast
from pathlib import Path
import json
import sys
import hashlib
import tempfile
import runpy
import numpy as np
import torch
from contextlib import nullcontext

HERE = Path(__file__).resolve().parent
ROOT = Path(".cache/rtx/follow")
LOCK = json.loads((HERE.parent / "gaps" / "lock.json").read_bytes())
CASES = {
    "flash": ("flash_attn.py", "_fwd_kernel"),
    "state": ("attention_fwd_triton1.py", "attention_fwd_kernel"),
    "edge": ("edge_kernel.py", "edge_attention"),
    "stream": ("edge_kernel.py", "stream_attention"),
}


def program(kind, device):
    name, symbol = CASES[kind]
    path = HERE / name if kind in ("edge", "stream") else Path(".cache/macgap") / name
    raw = path.read_bytes()
    if kind not in ("edge", "stream"):
        assert hashlib.sha256(raw).hexdigest() == LOCK[name]["sha256"]
    (fn,) = [
        f
        for f in ast.parse(raw).body
        if isinstance(f, ast.FunctionDef) and f.name == symbol
    ]
    if device == "mps":
        from metalport.compiler.block_ops import BlockKernel

        return BlockKernel(fn)
    with tempfile.TemporaryDirectory() as td:
        script = Path(td) / name
        script.write_text(
            "import triton\nimport triton.language as tl\n"
            + "\n".join(
                raw.decode().splitlines()[
                    fn.decorator_list[0].lineno - 1 : fn.end_lineno
                ]
            )
            + "\n"
        )
        return runpy.run_path(str(script))[symbol]


def cases():
    for n, d in [(128, 16), (128, 64), (256, 32), (256, 128)]:
        for causal in (False, True):
            yield "flash", n, n, d, causal, False
    for n, d in [(32, 16), (96, 32), (256, 64), (512, 128)]:
        for store in (False, True):
            for branch in (False, True):
                yield "state", n, n, d, branch, store
    for m, n in [(1, 1), (15, 19), (16, 64), (17, 63), (33, 7), (65, 53)]:
        for d in (16, 32, 64):
            for causal in (False, True):
                yield "edge", m, n, d, causal, False

    for m, n in [(1, 65), (17, 128), (65, 129), (127, 513)]:
        for d in (16, 32, 64):
            for causal in (False, True):
                yield "stream", m, n, d, causal, False


def launch(fn, i, case, device):
    kind, m, n, d, cond, save = case
    h = 1 if kind in ("edge", "stream") else 2
    rng = np.random.default_rng(37291 + i)
    dtype = np.float16 if kind == "flash" else np.float32
    host = [rng.uniform(-0.5, 0.5, (h, s, d)).astype(dtype) for s in (m, n, n)]
    q, k, v = [torch.from_numpy(x).to(device) for x in host]
    a, b, c = [torch.from_numpy(x).double() for x in host]
    scale = d**-0.5
    scores = (a @ b.mT) * scale
    ii = torch.arange(m)[:, None]
    jj = torch.arange(n)[None, :]
    out = torch.full_like(q, float("nan"))
    if kind == "state":
        chunks = n // 32
        hist = torch.full((h, chunks * d, d), -555.0, device=device)
        fn[(h,)](
            q,
            k,
            v,
            hist,
            out,
            n * d,
            d,
            1,
            chunks * d * d,
            d,
            n,
            scale,
            BT=32,
            BD=d,
            NT=chunks,
            STORE=save,
            IFCOND=cond,
            num_warps=8 if d == 128 else 4,
            num_stages=1 if d == 128 else 2,
        )
        ref = scores.masked_fill(ii // 32 < jj // 32, 0.0) @ c
        blocks = b.reshape(h, chunks, 32, d).mT @ c.reshape(h, chunks, 32, d)
        expected = (
            (blocks.cumsum(1) - blocks).reshape(hist.shape)
            if save
            else torch.full(hist.shape, -555.0)
        )
        extra = hist
    else:
        if cond:
            scores.masked_fill_(ii < jj, -torch.inf)
        ref = scores.softmax(-1) @ c
        if kind == "flash":
            extra = torch.empty((h, n), device=device)
            strides = (h * n * d, n * d, d, 1)
            fn[(n // 128, h)](
                q,
                k,
                v,
                scale,
                extra,
                out,
                *strides,
                *strides,
                *strides,
                *strides,
                1,
                h,
                n,
                BLOCK_M=128,
                BLOCK_N=64,
                DIM=d,
                IS_CAUSAL=cond,
                num_warps=4 if d <= 64 else 8,
                num_stages=2 if d == 128 else 4,
            )
            expected = torch.logsumexp(scores, -1) / np.log(2)
        else:
            buf = torch.full((m + 1, d + 3), -555.0, device=device)
            fn[((m + 15) // 16,)](q, k, v, buf, m, n, d, d + 3, scale, cond)
            out = buf[:m, :d].unsqueeze(0)
            extra = torch.cat((buf[-1], buf[:m, d:].reshape(-1)))
            expected = torch.full(extra.shape, -555.0)
    for val, original in zip((q, k, v), host):
        np.testing.assert_array_equal(val.cpu().numpy(), original)
    return [
        (t.cpu().numpy(), r.numpy()) for t, r in ((out, ref), (extra, expected))
    ], hashlib.sha256(b"".join(x.tobytes() for x in host)).hexdigest()


@torch.inference_mode()
def run(device, out):
    ROOT.mkdir(exist_ok=True, parents=True)
    saved = ROOT / "controls.npz"
    if device == "mps":
        import os
        from metalport.runtime import session

        assert os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] == "0"
        control = np.load(saved, allow_pickle=False)
    else:
        control = {}
    rows = []
    programs = {k: program(k, device) for k in CASES}
    with session("mps") if device == "mps" else nullcontext() as counts:
        for i, case in enumerate(cases()):
            checks, digest = launch(programs[case[0]], i, case, device)
            errors = [0.0, 0.0]
            for part, (got, ref) in enumerate(checks):
                key = f"v{i}_{part}"
                if device == "cuda":
                    control[key] = got
                exact = part == 1 and (
                    case[0] in ("edge", "stream") or case[0] == "state" and not case[-1]
                )
                tol = (
                    0
                    if exact
                    else 0.002
                    if case[0] == "flash"
                    else 1e-4
                    if case[0] == "state"
                    else 2e-5
                )
                for j, target in enumerate((ref, control[key])):
                    assert np.isfinite(got).all()
                    np.testing.assert_allclose(
                        got, target, atol=tol, rtol=0 if exact else 2e-5
                    )
                    errors[j] = max(
                        errors[j], float(np.max(np.abs(got.astype(float) - target)))
                    )
            rows.append(dict(case=case, inputs=digest, cpu=errors[0], cuda=errors[1]))
            if i in (7, 23, 59, 83):
                print(len(rows), case[0], flush=True)
        if device == "mps":
            assert counts["compiler/triton_blocks_mps"] == len(rows)
    if device == "cuda":
        np.savez_compressed(saved, **control)
    Path(out).write_text(
        json.dumps(dict(torch=torch.__version__, device=device, rows=rows), indent=1)
        + "\n"
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Checks required")
    run(*sys.argv[1:])
