"""Export safe, full-sized field inputs and compare NVIDIA results to M5 and CPU."""

import gzip
import hashlib
import json
import re
import sys
import shutil
from pathlib import Path
import numpy as np

D = Path(".cache/rtx/field")


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def prepare(legacy=False):
    import torch
    import metalport
    from metalport.compiler import use_compiler, OffsetTable
    from metalport import cupy_ops as cp
    from benchmarks.field.binary import cases, PANELS
    from benchmarks.field.architectures import inventory

    D.mkdir(exist_ok=True, parents=True)
    manifest = {}
    destination = D.parent / "legacy" if legacy else D
    for arch in [70, 72, 75] if legacy else [89, 80, 86, 87]:
        root = Path(f".cache/partial8/sm{arch}")
        report = json.load(
            gzip.open(f"evidence/field/architectures/cuda126/291-{arch}.json.gz")
        )
        assert report["seed"] == 18200000
        for panel in PANELS:
            assert inventory(root, arch, panel) == report["inputs"][panel]
            for i in range(200):
                k = f"{panel}-{i}"
                folder = destination / k
                folder.mkdir(exist_ok=True, parents=True)
                for suffix in ["ptx"] if legacy else ["cubin", "native.fatbin", "ptx"]:
                    src = (
                        root
                        / ("ptx" if suffix == "ptx" else "bin")
                        / panel
                        / f"{i}.{suffix}"
                    )
                    dst = folder / f"{arch}.{suffix}"
                    shutil.copyfile(src, dst)
                    manifest[str(dst.relative_to(destination))] = digest(dst)
    (destination / "manifest.json").write_text(json.dumps(manifest, sort_keys=True))
    if legacy:
        return
    arrays = {}
    rows = []

    def save(v):
        name = str(len(arrays))
        arrays[name] = v.cpu().numpy().copy()
        return name

    def arg(x, t):
        if x is None:
            return {"null": True}
        if isinstance(x, tuple):
            return {"table": [arg(y, "u64") for y in x]}
        if torch.is_tensor(x):
            if t.startswith("align"):
                assert int(re.search(r"\[(\d+)\]", t)[1]) == x.nbytes
                return {"value": save(x)}
            assert t == "u64"
            return {"data": save(x)}
        return {"scalar": t, "x": float(x) if t.startswith("f") else int(x)}

    def move(x):
        if isinstance(x, tuple):
            return tuple(map(move, x))
        return x.to("mps") if torch.is_tensor(x) else x

    def wrap(x):
        if isinstance(x, tuple):
            return tuple(map(wrap, x))
        return cp.asarray(x) if torch.is_tensor(x) else x

    with torch.inference_mode(), use_compiler(), metalport.enable("mps") as state:
        for panel in PANELS:
            tests = cases(panel, 18200000)
            for i in range(200):
                k = f"{panel}-{i}"
                asm = (D / k / "89.ptx").read_text()
                sig = re.search(r"\.entry\s+(\w+)\s*\(([^)]*)\)", asm)
                types = re.findall(r"\.param\s+\.(align[^,\n]+|\w+)", sig[2])
                op = cp.RawModule(path=str(D / k / "89.cubin")).get_function(sig[1])
                offsets = dict(op.compiled.pointer_outputs)
                for xs, expected, grid, block, *extra in tests[i]:
                    descriptors = [arg(x, t) for x, t in zip(xs, types, strict=True)]
                    buffers = list(map(move, xs))
                    bound = list(buffers)
                    for slot, base in offsets.items():
                        bound[slot] = OffsetTable(buffers[base], buffers[slot])
                    shared = extra[0] if extra else 0
                    op(grid, block, tuple(map(wrap, bound)), shared_mem=shared)

                    def check(desc, x, y):
                        if "table" in desc:
                            for child, a, b in zip(desc["table"], x, y, strict=True):
                                check(child, a, b)
                        if "data" in desc:
                            tol = 3e-5 if x.dtype == torch.float32 else 0
                            torch.testing.assert_close(x.cpu(), y, atol=tol, rtol=tol)
                            desc.update(metal=save(x), cpu=save(y))

                    for j, desc in enumerate(descriptors):
                        check(desc, buffers[j], expected.get(j, xs[j]))
                    rows.append(
                        dict(
                            key=k,
                            name=sig[1],
                            args=descriptors,
                            offsets=offsets,
                            grid=grid,
                            block=block,
                            shared=shared,
                        )
                    )
                if i % 50 == 0:
                    print(k, len(rows), flush=True)
        assert len(rows) == state.counts["compiler/llvm_metal"] == 806
    np.savez(D / "values.npz", **arrays)
    (D / "calls.json").write_text(json.dumps(rows))
    print("stored", len(rows), flush=True)


def hardware(arch, layout, expect_rejection=False):
    """Only execute reviewed images with full buffers, never the truncated probes."""
    import ctypes as C
    import cupy as cp

    root = D.parent / "legacy" if arch < 80 else D
    manifest = json.loads((root / "manifest.json").read_text())
    rows = json.loads((D / "calls.json").read_text())
    with np.load(D / "values.npz", allow_pickle=False) as data:
        arrays = dict(data)
    cp.cuda.Device(0).use()
    cp.zeros(1, dtype=np.uint8)
    lib = C.CDLL("libcuda.so.1")
    ptr = C.c_void_p

    def check(status):
        if status:
            raise RuntimeError(f"CUDA status {status}")

    def shape(dims):
        return tuple(dims) + (1,) * (3 - len(dims))

    def scalar(x):
        t = x["scalar"]
        if t[0] == "u":
            return {8: C.c_uint8, 32: C.c_uint32, 64: C.c_uint64}[int(t[1:])](x["x"])
        return {"f32": C.c_float, "f64": C.c_double}[t](x["x"])

    report = dict(
        arch=arch,
        layout=layout,
        manifest=digest(root / "manifest.json"),
        inputs=digest(D / "calls.json"),
        data=digest(D / "values.npz"),
        rows=[],
    )
    if expect_rejection:
        assert arch == 87 and layout in ("cubin", "native.fatbin")
        for key in sorted({r["key"] for r in rows}):
            file = root / key / f"{arch}.{layout}"
            assert digest(file) == manifest[str(file.relative_to(root))]
            status = lib.cuModuleLoad(C.byref(ptr()), str(file).encode())
            if status != 209:
                raise RuntimeError(f"{file}: unexpected CUDA status {status}")
            report["rows"].append([key, status])
        assert len(report["rows"]) == 400
        Path(f"rejected-{arch}-{layout}.json").write_text(json.dumps(report) + "\n")
        print(arch, layout, "400 load refusals", flush=True)
        return
    differences = {}
    for index, row in enumerate(rows):
        key = row["key"]
        file = root / key / f"{arch}.{layout}"
        assert digest(file) == manifest[str(file.relative_to(root))]
        module = ptr()
        fn = ptr()
        check(lib.cuModuleLoad(C.byref(module), str(file).encode()))
        try:
            check(lib.cuModuleGetFunction(C.byref(fn), module, row["name"].encode()))
            allocations = []
            guard = 256

            def storage(a, desc):
                a = np.ascontiguousarray(a)
                owner = cp.full(guard * 2 + a.nbytes, 0x75, dtype=cp.uint8)
                data = owner[guard : guard + a.nbytes]
                if a.nbytes:
                    data.set(a.view(np.uint8).reshape(-1))
                allocations.append((owner, a, desc))
                return ptr(owner.data.ptr + guard)

            def make(desc):
                if "null" in desc:
                    return ptr()
                if "value" in desc:
                    return C.create_string_buffer(arrays[desc["value"]].tobytes())
                if "data" in desc:
                    return storage(arrays[desc["data"]], desc)
                if "table" in desc:
                    return storage(
                        np.array(
                            [make(x).value or 0 for x in desc["table"]], dtype=np.uint64
                        ),
                        None,
                    )
                return scalar(desc)

            args = list(map(make, row["args"]))
            par = (ptr * len(args))(*(C.addressof(obj) for obj in args))
            cp.cuda.get_current_stream().synchronize()
            check(
                lib.cuLaunchKernel(
                    fn,
                    *shape(row["grid"]),
                    *shape(row["block"]),
                    row["shared"],
                    ptr(),
                    par,
                    ptr(),
                )
            )
            check(lib.cuCtxSynchronize())
            offsets = {
                id(row["args"][int(slot)]): args[base].value
                for slot, base in row["offsets"].items()
            }
            maxerr = [0.0, 0.0]
            for buf, initial, desc in allocations:
                host = buf.get()
                assert (host[:guard] == 0x75).all() and (host[-guard:] == 0x75).all(), (
                    "guard",
                    key,
                )
                a = host[guard:-guard].view(initial.dtype).reshape(initial.shape)
                if desc is None:
                    assert np.array_equal(a, initial)
                    continue
                if id(desc) in offsets:
                    base = offsets[id(desc)]
                    slot = next(
                        int(s)
                        for s in row["offsets"]
                        if id(desc) == id(row["args"][int(s)])
                    )
                    width = arrays[
                        row["args"][row["offsets"][str(slot)]]["data"]
                    ].itemsize
                    assert ((a - base) % width == 0).all()
                    a = (a - base) // width
                for j, reference in enumerate(("cpu", "metal")):
                    exp = arrays[desc[reference]]
                    tol = (
                        3e-5
                        if exp.dtype == np.float32
                        and not np.array_equal(initial, arrays[desc["cpu"]])
                        else 0
                    )
                    if not np.allclose(a, exp, rtol=tol, atol=tol):
                        raise AssertionError(
                            (
                                key,
                                index,
                                reference,
                                a.shape,
                                a.flatten()[:6],
                                exp.flatten()[:6],
                                tol,
                            )
                        )
                    changed = a != exp
                    if changed.any():
                        if reference == "metal":
                            differences[desc["metal"]] = a.copy()
                        maxerr[j] = max(
                            maxerr[j],
                            float(
                                np.max(np.abs(a[changed].astype(float) - exp[changed]))
                            ),
                        )
            report["rows"].append([key, *maxerr, len(allocations)])
        finally:
            check(lib.cuModuleUnload(module))
    assert len(report["rows"]) == 806
    np.savez_compressed(f"delta-{arch}-{layout}.npz", **differences)
    Path(f"field-{arch}-{layout}.json").write_text(
        json.dumps(report, separators=(",", ":")) + "\n"
    )
    print(arch, layout, len(report["rows"]), flush=True)


def paired_metal(arch, layout):
    import torch
    import metalport
    from metalport.compiler import use_compiler, OffsetTable
    from metalport import cupy_ops as cp

    root = D.parent / "legacy" if arch < 80 else D
    manifest = json.loads((root / "manifest.json").read_bytes())
    calls = json.loads((D / "calls.json").read_bytes())
    delta_file = D.parent / f"delta-{arch}-{layout}.npz"
    with np.load(delta_file, allow_pickle=False) as delta:
        differences = dict(delta)
    with np.load(D / "values.npz", allow_pickle=False) as data:
        arrays = dict(data)

    def make(x):
        if "table" in x:
            return tuple(map(make, x["table"]))
        if "null" in x:
            return None
        if "scalar" in x:
            return np.uint8(x["x"]) if x["scalar"] == "u8" else x["x"]
        return torch.from_numpy(arrays[x.get("data", x.get("value"))]).to("mps")

    def wrap(x):
        if isinstance(x, tuple):
            return tuple(map(wrap, x))
        return cp.asarray(x) if torch.is_tensor(x) else x

    report = dict(
        arch=arch,
        layout=layout,
        torch=torch.__version__,
        delta=digest(delta_file),
        manifest=digest(root / "manifest.json"),
        inputs=digest(D / "calls.json"),
        data=digest(D / "values.npz"),
        rows=[],
    )
    with torch.inference_mode(), use_compiler(), metalport.enable("mps") as state:
        for row in calls:
            path = root / row["key"] / f"{arch}.{layout}"
            assert digest(path) == manifest[str(path.relative_to(root))]
            fn = cp.RawModule(path=str(path)).get_function(row["name"])
            args = list(map(make, row["args"]))
            bound = list(args)
            for slot, base in row["offsets"].items():
                bound[int(slot)] = OffsetTable(args[base], args[int(slot)])
            fn(
                tuple(row["grid"]),
                tuple(row["block"]),
                tuple(map(wrap, bound)),
                shared_mem=row["shared"],
            )

            errors = [0.0]

            def verify(desc, x):
                if "table" in desc:
                    return all(
                        [verify(d, v) for d, v in zip(desc["table"], x, strict=True)]
                    )
                if "data" in desc:
                    v = x.cpu().numpy()
                    for name in ("metal", "cpu", "cuda"):
                        ref = (
                            arrays[desc[name]]
                            if name != "cuda"
                            else differences.get(desc["metal"], arrays[desc["metal"]])
                        )
                        if name == "cuda" and not np.array_equal(v, ref):
                            errors.append(float(np.max(np.abs(v.astype(float) - ref))))
                        tol = (
                            3e-5
                            if v.dtype == np.float32
                            and not np.array_equal(
                                arrays[desc["data"]], arrays[desc["cpu"]]
                            )
                            else 0
                        )
                        np.testing.assert_allclose(
                            v, ref, atol=tol, rtol=tol, equal_nan=False
                        )
                    return np.array_equal(v, arrays[desc["metal"]])
                return True

            matches = all(
                [verify(d, v) for d, v in zip(row["args"], args, strict=True)]
            )
            report["rows"].append([row["key"], matches, max(errors)])
        assert len(report["rows"]) == state.counts["compiler/llvm_metal"] == 806
        report["counts"] = dict(state.counts)
    print(arch, layout, sum(r[1] for r in report["rows"]), flush=True)
    (D.parent / f"metal-{arch}-{layout}.json").write_text(json.dumps(report))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    if sys.argv[1] == "metal":
        paired_metal(int(sys.argv[2]), sys.argv[3])
    elif sys.argv[1] == "cuda":
        hardware(int(sys.argv[2]), sys.argv[3], sys.argv[4:] == ["--expect-rejection"])
    elif sys.argv[1] in ("prepare", "legacy"):
        prepare(sys.argv[1] == "legacy")
    else:
        raise ValueError("Expected prepare, legacy, metal or cuda")
