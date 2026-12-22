"""Paired numerical checks on real CUDA modules and the Metal lowering."""

import json
import sys
import time
import collections
import traceback
import numpy as np
from program import D, digest, rows, inputs, execute
from contextlib import ExitStack

SEED = 512304
SIGNED = 912304
G = 128
CANARY = -3141.25


def check(a, ref, inp=False, *, ratios):
    if inp:
        np.testing.assert_array_equal(a, ref)
        return 0.0
    assert np.isfinite(a).all()
    err = float(np.max(np.abs(a.astype(float) - ref)))
    target = ref.astype(float)
    ratios.append(float(np.max(np.abs(a - target) / (3e-5 + 3e-5 * np.abs(target)))))
    assert np.isfinite(ratios[-1])
    return err


def compare(i, r, device, layout, worker, seed):
    key = i + seed
    if seed == SIGNED:
        # Decide the input domain entirely on the CPU before any launch.
        try:
            ref = execute(r, key, None)
            interval = None
        except ValueError:
            interval = (0.25, 0.875)
            ref = execute(r, key, interval)
    else:
        interval = (0.25, 0.875)
        ref = execute(r, key, interval)
    init = inputs(r["sizes"], key, interval)
    args = [np.pad(x, G, constant_values=CANARY) for x in init.values()]
    before = digest(b"".join(a.tobytes() for a in args))
    raw, info = worker(i, r, args, layout)
    vs_cpu = vs_cuda = 0.0
    out = {}
    cpu_ratios, cuda_ratios, original_ratios = [], [], []
    for (k, x), v in zip(init.items(), raw, strict=True):
        assert (
            (v[:G] == CANARY).all()
            and (v[-G:] == CANARY).all()
            and v.size == x.size + G * 2
        ), "write boundary"
        vs_cpu = max(
            vs_cpu, check(v[G:-G], ref[k], k.startswith("in_ptr"), ratios=cpu_ratios)
        )
        if "out" in k:
            out[k] = v[G:-G].copy()
    if layout in ("extension", "source"):
        with np.load(D / "ref" / f"{key}-ptx.npz", allow_pickle=False) as control:
            for k, v in out.items():
                vs_cuda = max(vs_cuda, check(v, control[k], ratios=original_ratios))
    if device == "cuda":
        np.savez_compressed(D / "ref" / f"{key}-{layout}.npz", **out)
    else:
        with np.load(D / "ref" / f"{key}-{layout}.npz", allow_pickle=False) as control:
            assert list(control) == list(out)
            for k, v in out.items():
                vs_cuda = max(vs_cuda, check(v, control[k], ratios=cuda_ratios))
    return dict(
        signed=interval is None,
        inputs=before,
        output=digest(b"".join(a.tobytes() for a in out.values())),
        cpu=vs_cpu,
        cuda=vs_cuda,
        guards=len(args),
        tolerance_ratio=max(cuda_ratios, default=0.0),
        cpu_ratio=max(cpu_ratios),
        original_ratio=max(original_ratios, default=0.0),
        **info,
    )


def run(device, layouts, stem, start=0, stop=1000, seed=SEED, only=None):
    import torch
    import os

    assert __debug__ and device in ("mps", "cuda")
    assert set(layouts) <= set(("cubin", "ptx", "source", "extension"))
    if device == "mps":
        assert (
            torch.backends.mps.is_available()
            and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "0"
        )
    else:
        assert torch.cuda.is_available()
    exports = [json.loads(t) for t in (D / "exports.jsonl").read_text().splitlines()]
    panel = rows()
    stop = min(stop, len(panel))
    assert 0 <= start < stop
    (D / "ref").mkdir(exist_ok=True)
    with ExitStack() as stack:
        stack.enter_context(torch.inference_mode())
        if device == "cuda":
            import cupy as cp
        else:
            import metalport
            from metalport.compiler import use_compiler
            from metalport import cupy_ops as cp

            stack.enter_context(use_compiler())
            state = stack.enter_context(metalport.enable("mps"))

        if device == "cuda" and "extension" in layouts:
            from source import build

            for batch in range(start, stop, 100):
                build(batch, min(batch + 100, stop), panel, seed == SIGNED)
                print("built", batch, flush=True)

        def kernel(i, r, args, layout):
            if layout in ("extension", "source"):
                from source import call

                return call(
                    i,
                    r,
                    args,
                    layout,
                    device,
                    cp,
                    torch,
                    state if device == "mps" else None,
                    G,
                    seed == SIGNED,
                )
            path = D / "images" / f"{i}.{layout}"
            sha = digest(path.read_bytes())
            assert exports[i]["i"] == i and exports[i][layout] == sha
            op = cp.RawModule(path=str(path)).get_function(r["name"])
            vec = [cp.asarray(a.copy()) for a in args]
            ptrs = [v[G:-G] for v in vec]
            extra = [np.uint64(0)] * 2 if device == "cuda" else [None, None]
            if device == "mps":
                before = state.counts["compiler/llvm_metal"]
            op(((r["n"] + 31) // 32,), (32,), (*ptrs, np.int32(r["n"]), *extra))
            values = [cp.asnumpy(t) for t in vec]
            if device == "mps":
                assert state.counts["compiler/llvm_metal"] == before + 1
            return values, dict(image=sha)

        counts = collections.Counter()
        t = time.time()
        with (D / (stem + ".jsonl")).open("w") as f:
            for i, r in enumerate(panel):
                if i < start or i >= stop:
                    continue
                for layout in layouts:
                    if only is not None and (i, layout) not in only:
                        continue
                    try:
                        rec = compare(i, r, device, layout, kernel, seed)
                        if any(
                            rec[k] > 1
                            for k in ("cpu_ratio", "tolerance_ratio", "original_ratio")
                        ):
                            counts["errors"] += 1
                        else:
                            counts[layout] += 1
                    except Exception as exc:
                        if not counts["errors"]:
                            traceback.print_exc()
                        rec = dict(error=type(exc).__name__ + " " + str(exc)[:190])
                        counts["errors"] += 1
                    print(
                        json.dumps(dict(i=i, layout=layout, seed=seed, **rec)),
                        file=f,
                        flush=True,
                    )
                if i % 100 == 99:
                    print(i + 1, dict(counts), round(time.time() - t, 1), flush=True)
        print(dict(counts), flush=True)
        if counts["errors"]:
            raise SystemExit(1)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable checks")
    run(sys.argv[1], sys.argv[2].split(","), sys.argv[3], *map(int, sys.argv[4:]))
