"""Source-locked independent CUDA and Metal runs. No upstream module initialization."""

import ast
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys
import tempfile

import numpy as np
import torch

D = Path(".cache/rtx/compiler_pair")
HERE = Path(__file__).parent
LOCK = json.loads((HERE / "lock.json").read_bytes())


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def source(file, fetch=False, lock=LOCK):
    item = lock[file]
    path = D / file
    if fetch and not path.exists():
        from urllib.request import urlopen

        path.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(
            "https://raw.githubusercontent.com/{repo}/{commit}/{path}".format(**item),
            timeout=30,
        ) as resp:
            data = resp.read(1 << 20)
        assert sha(data) == item["sha256"]
        path.write_bytes(data)
    raw = path.read_bytes()
    assert sha(raw) == item["sha256"]
    return raw.decode()


def triton_body(file, name):
    raw = source(file)
    (node,) = [
        f
        for f in ast.parse(raw).body
        if isinstance(f, ast.FunctionDef) and f.name == name
    ]
    assert ast.unparse(node.decorator_list[-1]).startswith("triton.jit")
    return (
        "\n".join(
            raw.splitlines()[node.decorator_list[-1].lineno - 1 : node.end_lineno]
        )
        + "\n"
    )


def jit(file, name, device):
    body = triton_body(file, name)
    if device == "cuda":
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / file
            path.write_text("import triton\nimport triton.language as tl\n" + body)
            return runpy.run_path(str(path))[name]
    from metalport.compiler.block_ops import BlockKernel

    return BlockKernel(ast.parse(body).body[0])


def inputs(file, name, step, rng):
    def x(*shape):
        return rng.integers(-64, 65, shape, dtype=np.int32).astype(np.float32) / 128

    def out(*shape):
        return np.full(shape, -91, np.float32)

    m = (2, 3, 5, 7)[step]
    n = (7, 32, 63, 121)[step]
    p = n + 3
    width = 1 << max(4, (n - 1).bit_length())
    a, b, g = x(m, p), x(m, p), x(m, p)
    u, v, h = [w[:, :n].astype(float) for w in (a, b, g)]
    y = out(m, p)

    def fill(w):
        z = y.copy()
        z[:, :n] = w
        return z

    eps = 1e-4
    grid = (m,)
    if "cumsum" in file:
        # No implicit value for a masked-out lane. Use complete blocks.
        bt = (16, 32, 16, 64)[step]
        t = bt * (step + 1)
        vec = "vector" in file or file == "reversed_cumsum.py"
        shape = (m, t, 32) if vec else (m, t)
        a = x(*shape)
        reverse = "reversed" in file
        ref = np.cumsum(a[:, ::-1] if reverse else a, axis=1, dtype=np.float64)
        if reverse:
            ref = ref[:, ::-1]
        args = [a, out(*shape)]
        if vec:
            return (2, m), args + [t * 32, 32, 1, t, 32, bt, 16], {1: ref}
        return grid, args + [t, bt], {1: ref}
    if "ssm" in file:
        t = step + 2
        start, lam, z, dy = x(m, n), x(n), x(t, m, n), x(t, m, n)
        states = [start.astype(float)]
        for value in z:
            states.append(states[-1] * lam + value)
        states = np.stack(states)
        grid = ((m * n + 31) // 32,)
        if "forward" in name:
            return grid, [start, z, lam, out(*z.shape), t, m, n, 32], {3: states[1:]}
        ds = np.zeros_like(states[0])
        dx = np.empty_like(states[1:])
        dl = ds.copy()
        previous = states.astype(np.float32)
        for i in reversed(range(t)):
            dx[i] = ds + dy[i]
            dl += dx[i] * previous[i]
            ds = dx[i] * lam
        return (
            grid,
            [
                start,
                lam,
                previous[1:].copy(),
                out(m, n),
                out(*z.shape),
                out(m, n),
                dy,
                t,
                m,
                n,
                32,
            ],
            {3: ds, 4: dx, 5: dl},
        )
    if "swiglu" in file:
        sig = 1 / (1 + np.exp(-u))
        grid = (m, (n + 31) // 32)
        if "bwd" in name:
            return (
                grid,
                [a, b, g, y, y.copy(), y.copy()] + [p] * 6 + [n, 32, True],
                {
                    3: fill(u * sig * v),
                    4: fill(sig * (1 + u * (1 - sig)) * v * h),
                    5: fill(u * sig * h),
                },
            )
        return grid, [a, b, y, p, p, p, n, 32], {2: fill(u * sig * v)}
    if "softmax" in file or "square" in file:
        masked = file == "softmax_triton3.py"
        s = u + v if masked else u
        r = np.exp(s - s.max(1, keepdims=True))
        return (
            grid,
            ([y, a, p, n, b, width] if masked else [y, a, p, p, n, width]),
            {0: fill(u * u if "square" in file else r / r.sum(1, keepdims=True))},
        )
    if "layernorm" in file:
        # This source includes padded lanes in variance. Use complete rows.
        w, bias = x(width), x(width)
        a = x(m, width)
        u = a.astype(float)
        mu = u.mean(1)
        std = (u.var(1) + eps) ** -0.5
        return (
            grid,
            [
                out(m, width),
                width,
                a,
                width,
                w,
                bias,
                out(m),
                out(m),
                width,
                eps,
                width,
            ],
            {0: (u - mu[:, None]) * std[:, None] * w + bias, 6: std, 7: mu},
        )
    if "rms" in file:
        w = x(n)
        y = out(m, 2 * p)
        a = x(m, 2 * p)
        u = a[:, : 2 * n : 2].astype(float)
        ref = y.copy()
        ref[:, : 2 * n : 2] = (
            u * w / (np.mean(u * u, axis=1, keepdims=True) + eps) ** 0.5
        )
        return grid, [y, a, w, 2 * p, 2, 2 * p, 2, n, eps, width], {0: ref}
    assert "l2_norm" in file
    r = np.sum(u * u, axis=1, keepdims=True) + eps
    if "bwd" in name:
        return (
            grid,
            [a, b, y, p, n, eps, width],
            {2: fill((v - u * np.sum(u * v, axis=1, keepdims=True) / r) / np.sqrt(r))},
        )
    return grid, [a, y, p, n, eps, width], {1: fill(u / np.sqrt(r))}


def fingerprint(args):
    h = hashlib.sha256()
    for v in args:
        if isinstance(v, np.ndarray):
            h.update(str((v.shape, v.dtype.str)).encode())
            h.update(v.tobytes())
        else:
            h.update(repr((type(v).__name__, v)).encode())
    return h.hexdigest()


def check(args, got, targets, oracle, key, device):
    report = dict(inputs=fingerprint(args), cpu=0.0, cuda=0.0)
    for j, orig in enumerate(args):
        if not isinstance(orig, np.ndarray):
            continue
        result = got[j]
        if j not in targets:
            np.testing.assert_array_equal(result, orig)
            continue
        k = f"{key}_{j}"
        if device == "cuda":
            oracle[k] = result.copy()
        ref = targets[j]
        pad = ref == -91
        np.testing.assert_array_equal(result[pad], ref[pad])
        for kind, control in (("cpu", ref), ("cuda", oracle[k])):
            # Causal attention explicitly stores negative infinity.
            assert np.array_equal(np.isneginf(ref), np.isneginf(result))
            assert np.array_equal(np.isneginf(control), np.isneginf(result))
            assert np.isfinite(result[~np.isneginf(ref)]).all()
            np.testing.assert_allclose(result, control, atol=3e-5, rtol=3e-5)
            report[kind] = max(
                report[kind],
                float(
                    np.max(
                        abs(
                            result.astype(float)[np.isfinite(ref)]
                            - control[np.isfinite(ref)]
                        )
                    )
                ),
            )
    return report


@torch.inference_mode()
def run(area, device, phase, dest):
    assert (
        device in ("cuda", "mps")
        and phase in ("before", "main", "reserve", "all")
        and area in ("U02", "U01")
    )
    if device == "mps":
        assert os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] == "0"
    controls = D / (area + ".npz")
    oracle = {} if device == "cuda" else np.load(controls, allow_pickle=False)
    rows = []
    for file, meta in LOCK.items():
        if file.endswith(".py") != (area == "U02"):
            continue
        for name, group in meta["entries"].items():
            if phase != "all" and ("main" if phase == "before" else phase) != group:
                continue
            key = file + "_" + name
            reason = None
            try:
                if area == "U02":
                    fn = jit(file, name, device)
                    make = inputs
                else:
                    from cuda_panel import compile_kernel, vectors

                    fn = compile_kernel(source(file), name, device)
                    make = vectors
            except Exception as exc:
                reason = f"{type(exc).__name__} {str(exc)[:160]}"
                if device == "cuda":
                    raise
            for step in range(4):
                index = key + str(step)
                rng = np.random.default_rng(int(sha(index.encode())[:8], 16))
                grid, args, expected = make(file, name, step, rng)
                row = dict(
                    file=file,
                    name=name,
                    group=group,
                    step=step,
                    inputs=fingerprint(args),
                )
                if device == "cuda":
                    oracle[index] = row["inputs"]
                else:
                    assert oracle[index].item() == row["inputs"]
                try:
                    if reason:
                        raise RuntimeError(reason)
                    if area == "U02":
                        vals = [
                            torch.from_numpy(v).to(device)
                            if isinstance(v, np.ndarray)
                            else v
                            for v in args
                        ]
                        fn[grid](*vals, num_warps=1)
                        got = [
                            v.cpu().numpy() if torch.is_tensor(v) else v for v in vals
                        ]
                    else:
                        got = fn(grid, args)
                    row.update(check(args, got, expected, oracle, index, device))
                except Exception as exc:
                    if device == "cuda":
                        raise
                    row["error"] = f"{type(exc).__name__} {str(exc)[:180]}"
                rows.append(row)
            print(
                name,
                sum("error" not in r for r in rows[-4:]),
                next((r.get("error") for r in rows[-4:] if "error" in r), ""),
                flush=True,
            )
    if device == "cuda":
        np.savez_compressed(controls, **oracle)
    Path(dest).write_text(
        json.dumps(
            dict(
                device=device,
                torch=torch.__version__,
                area=area,
                phase=phase,
                rows=rows,
            ),
            indent=1,
        )
        + "\n"
    )
    if phase != "before" and any("error" in r for r in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    if sys.argv[1:] == ["fetch"]:
        for f in LOCK:
            source(f, True)
    else:
        run(*sys.argv[1:])
