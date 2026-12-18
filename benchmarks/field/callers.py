"""Run reviewed caller slices from four upstream projects against NumPy."""

import argparse
import contextlib
import io
import json
import os
import tempfile
import textwrap
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import metalport
from benchmarks.cupy.run import CACHE, LOCK, cases, check
from metalport import cupy_ops as cp
from metalport.benchmark import runtime_info
from metalport.compat import transform
from metalport.compiler import use_compiler


def sources():
    # Exact line ranges in the hashed Python files. Ignore dataset and UI
    # code. Never import the downloaded modules or fetch their dependencies.
    panel = cases()

    def read(i):
        r = panel[i]
        text = check((CACHE / "cp" / (r["key"] + ".txt")).read_bytes(), r["file"])
        return [s + "\n" for s in text.decode().splitlines()]

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "fixture.py"
        for i in (124, 146, 79):
            lines = read(i)
            text = "".join(
                lines if i in (146, 79) else lines[:2] + lines[9:48] + lines[59:77]
            )
            path.write_text(text)
            code, _ = transform(path, package_root=Path(folder))
            env = dict(time=time)
            exec(code, env)
            assert env["cp"] is cp
            if i == 124:
                filter_image = env["cellular_automaton_filter"]
            elif i == 79:
                nms = env["nms_gpu"]
            else:
                video = env["ZeroCopyPipeline"]
    lines = read(85)
    class_tile = "".join(lines[29:85]) + textwrap.dedent("".join(lines[153:160]))
    feature_tile = "".join(lines[88:148]) + textwrap.dedent("".join(lines[161:169]))
    update = textwrap.dedent("".join(lines[189:208]))
    return (
        filter_image,
        video,
        nms,
        [
            compile(s + update, "training.py", "exec")
            for s in (class_tile, feature_tile)
        ],
    )


def neighborhood(fn, rng, h, w):
    x = rng.integers(0, 256, (h, w), dtype=np.uint8)
    x[rng.random((h, w)) < 0.25] = 0
    x[rng.random((h, w)) < 0.25] = 250
    xp = np.pad(x, 1, mode="edge")
    items = (
        np.lib.stride_tricks.sliding_window_view(xp, (3, 3))
        .reshape(h, w, 9)
        .astype(np.int32)
    )
    valid = (items != 0) & (items != 250)
    count = valid.sum(-1)
    choices = np.sort(np.where(valid, items, 256), axis=-1)
    expected = np.where(
        count == 0, x, np.where(count >= 3, choices[:, :, 1], choices[:, :, 0])
    )
    with contextlib.redirect_stdout(io.StringIO()):
        y = fn(x)
    np.testing.assert_array_equal(y, expected)
    return 0.0


def vision(cls, rng, h, w):
    data = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    a = cp.asarray(data)
    obj = cls(w, h)
    n = max(1, min(h, w) // 2)
    ref = (
        data[:: h // n, :: w // n, :][:n, :n, :].transpose(2, 0, 1)[None].astype("f")
        / 255
    )
    y = obj.preprocess_for_yolo(a, n).get()
    np.testing.assert_allclose(y, ref, rtol=1e-6, atol=1e-7)
    boxes = np.array(
        [[0, 0, w - 1, h - 1, 60, 100, 255, 1], [2, 1, w // 2, h // 2, 127, 0, 250, 0]],
        "f",
    )
    obj.draw_overlays_in_vram(a, cp.asarray(boxes))
    yy, xx = np.indices((h, w))
    for x1, y1, x2, y2, r, g, b, d in boxes[::-1]:
        mask = (
            (np.minimum(abs(yy - y1), abs(yy - y2)) <= d) & (xx >= x1) & (xx <= x2)
        ) | ((np.minimum(abs(xx - x1), abs(xx - x2)) <= d) & (yy >= y1) & (yy <= y2))
        data[mask] = [r, g, b]
    np.testing.assert_array_equal(a.get(), data)
    return float(abs(y - ref).max())


def step(code, rng, n, k, c):
    x = rng.normal(size=(n, k)).astype("f")
    x[rng.random(x.shape) < 0.5] = 0.0
    x[0, :] = 1.0
    i, j = x.nonzero()
    ptr = np.r_[0, np.cumsum(np.bincount(i, minlength=n))].astype("i")
    weights = rng.normal(size=(k, c)).astype("f") * 0.03
    scores = x @ weights
    targets = np.eye(c, dtype="f")[rng.integers(0, c, n)]
    exp = np.exp(scores - scores.max(1, keepdims=True))
    prob = exp / exp.sum(1, keepdims=True)
    lr = np.float32(0.2)
    ref = weights - (lr / n) * (x.T @ (prob - targets))
    env = dict(
        cp=cp,
        n_samples=n,
        n_features=k,
        n_classes=c,
        blocks_per_grid=(n,),
        lr=lr,
        X_sparse_cpu=SimpleNamespace(nnz=len(i)),
        d_X_data=cp.asarray(x[i, j]),
        d_X_indptr=cp.asarray(ptr),
        d_X_indices=cp.asarray(j.astype("i")),
        d_scores=cp.asarray(scores),
        d_weights=cp.asarray(weights),
        d_y_one_hot=cp.asarray(targets),
    )
    exec(code, env)
    y = env["d_weights"].get()
    np.testing.assert_allclose(env["d_probabilities"].get(), prob, rtol=3e-5, atol=3e-5)
    np.testing.assert_allclose(y, ref, rtol=3e-5, atol=3e-5)
    return float(abs(y - ref).max())


def suppression(op, rng, n):
    # Device code uses >= for suppression. Its CPU sibling uses >.
    # Compare the source behavior, including pairs at the exact threshold.
    boxes = rng.integers(0, 55, (n, 4)).astype("f")
    boxes[:, 2:] += 1
    conf = rng.permutation(n).astype("f")
    if n > 2:
        boxes[:2] = [[0, 0, 20, 20], [0, 0, 10, 20]]
        conf[:2] = [n + 1, n + 2]
    args = (cp.asarray(boxes), cp.asarray(conf))
    order = np.argsort(conf)[::-1]
    keep = []
    while len(order) and len(keep) < 300:
        i = order[0]
        keep.append(i)
        tail = order[1:]
        p = boxes[i]
        q = boxes[tail]
        size = np.minimum(p[:2] + p[2:], q[:, :2] + q[:, 2:]) - np.maximum(
            p[:2], q[:, :2]
        )
        overlap = np.maximum(0, size).prod(1)
        area = p[2:].prod() + q[:, 2:].prod(1) - overlap
        order = tail[overlap < area * 0.5]
    result = op(*args, 0.5).get()
    assert result.dtype == np.uint32
    np.testing.assert_array_equal(result, keep)
    np.testing.assert_array_equal(args[0].get(), boxes)
    np.testing.assert_array_equal(args[1].get(), conf)
    return 0.0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--seed", type=int, default=885000)
    p.add_argument("--count", type=int, default=1)
    a = p.parse_args()
    assert (
        __debug__
        and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "0"
        and torch.backends.mps.is_available()
    )
    info = runtime_info(torch)
    totals = {}
    with torch.inference_mode(), use_compiler(), metalport.enable("mps") as state:
        f, v, nms, updates = sources()
        for j in range(a.count):
            rng = np.random.default_rng(a.seed + j)
            h, w = map(int, rng.integers(3, 130, 2))
            n, k = map(int, rng.integers(4, 60, 2))
            c = (3, 17, 32, 59, 128, 271)[j % 6]
            width = (1, 2, 3, 63, 64, 65, 127, 128, 129, 513)[j % 10]
            for name, fn, args in [
                ("nms", suppression, (nms, rng, width)),
                ("filter", neighborhood, (f, rng, h, w)),
                ("video", vision, (v, rng, h, w)),
                ("classes", step, (updates[0], rng, n, k, c)),
                ("features", step, (updates[1], rng, n, k, c)),
            ]:
                row = totals.setdefault(name, dict(count=0, max_abs=0.0))
                if "failure" in row:
                    continue
                try:
                    old = state.counts["compiler/llvm_metal"]
                    err = fn(*args)
                    assert state.counts["compiler/llvm_metal"] == old + 1
                    row["max_abs"] = max(err, row["max_abs"])
                    row["count"] += 1
                except Exception as exc:
                    import traceback

                    traceback.print_exc()
                    row["failure"] = str(exc)[:164] or type(exc).__name__
            if j % 100 == 0:
                print(j + 1, totals, flush=True)
    assert info == runtime_info(torch)
    a.output.write_text(
        json.dumps(
            dict(
                software=info,
                manifest=LOCK,
                seed=a.seed,
                count=a.count,
                implicit_fallback=False,
                rows=totals,
            ),
            indent=2,
        )
        + "\n"
    )
    print(totals)
    if any(r["count"] != a.count for r in totals.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
