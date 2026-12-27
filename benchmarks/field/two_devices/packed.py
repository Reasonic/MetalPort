"""Check packed integer CUDA and PTX via exact input and output fingerprints."""
import hashlib
import json
from pathlib import Path
import tempfile
import subprocess
import sys

import numpy as np

PTX = """.version 8.5
.target sm_89
.address_size 64
.visible .entry op(.param .u64 x,.param .u64 y,.param .u64 z,.param .u64 out){
.reg .b64 %rd<14>;
.reg .b32 %r<6>;
ld.param.u64 %rd10, [x];
ld.param.u64 %rd11, [y];
ld.param.u64 %rd12, [z];
ld.param.u64 %rd13, [out];
mov.u32 %r1, %tid.x;
mul.wide.u32 %rd5, %r1, 4;
cvta.to.global.u64 %rd1, %rd10;
add.u64 %rd6, %rd1, %rd5;
cvta.to.global.u64 %rd2, %rd11;
add.u64 %rd7, %rd2, %rd5;
cvta.to.global.u64 %rd3, %rd12;
add.u64 %rd8, %rd3, %rd5;
cvta.to.global.u64 %rd4, %rd13;
add.u64 %rd9, %rd4, %rd5;
ld.global.u32 %r2, [%rd6];
ld.global.u32 %r3, [%rd7];
ld.global.u32 %r4, [%rd8];
OPCODE %r5, %r2, %r3, %r4;
st.global.u32 [%rd9], %r5;
ret;
}
"""


def kernel(half, sign, vector):
    t = "int" if sign == "s" else "unsigned int"
    prefix = "" if sign == "s" else "u"
    a, b = "x[i]", "y[i]"
    fn = {"sad": "__" + prefix + "sad", "dot": "__dp4a"}.get(half, "__dp2a_" + half)
    if vector:
        lhs = "char4" if half == "dot" else "short2"
        a = f"reinterpret_cast<const {prefix}{lhs}*>(x)[i]"
        b = f"reinterpret_cast<const {prefix}char4*>(y)[i]"
    return f'''extern "C" __global__ void packed(const {t}* x, const {t}* y,
            const {t}* z, {t}* dst) {{
        int i=threadIdx.x;
        dst[i]={fn}({a}, {b}, z[i]);
    }}'''


def fixture(seed):
    x = np.random.default_rng(seed).integers(-2**31, 2**31, (3, 256), dtype=np.int32)
    x[:, :5] = [[-1, -2147483648, 2147483647, -2147450880, 0],
                [2147483647, 2147483647, -2147483648, -2139062144, -1],
                [2147483647, -2147483648, 0, 2147483647, -1]]
    return x


def reference(values, op, a, b):
    x, y, z = values
    if op == "sad":
        dt = np.int32 if a == "s" else np.uint32
        add = abs(x.view(dt).astype(np.int64) - y.view(dt).astype(np.int64))
    else:
        right = y.view(np.int8 if b == "s" else np.uint8).reshape(-1, 4)
        if op == "dot":
            left = x.view(np.int8 if a == "s" else np.uint8).reshape(-1, 4)
            lanes = right
        else:
            left = x.view(np.int16 if a == "s" else np.uint16).reshape(-1, 2)
            lanes = right[:, :2] if op == "lo" else right[:, 2:]
        add = (left.astype(np.int64) * lanes).sum(axis=1)
    return (add + z).astype(np.int32)


def variants():
    for sign in ("s", "u"):
        yield "sad", sign, sign, "ptx", f"sad.{sign}32"
        yield "sad", sign, sign, "scalar", kernel("sad", sign, False)
        for half in ("lo", "hi", "dot"):
            ins = "dp4a" if half == "dot" else "dp2a." + half
            for other in ("s", "u"):
                yield half, sign, other, "ptx", f"{ins}.{sign}32.{other}32"
            for vector in (False, True):
                yield half, sign, sign, "vector" if vector else "scalar", kernel(half, sign, vector)


def run(cp, folder, images=None, assemble=False):
    rows = []
    for idx, (op, a, b, route, src) in enumerate(variants()):
        if images is not None:
            if route != "ptx":
                continue
            path = images / (src + ".cubin")
            if assemble:
                ptx = folder / f"packed_{idx}.ptx"
                ptx.write_text(PTX.replace("OPCODE", src).replace("){", ")\n.reqntid 256, 1, 1\n{"))
                subprocess.run(["ptxas", "-arch=sm_89", str(ptx), "-o", str(path)], check=True)
            route = "cubin"
            fn = cp.RawModule(path=str(path)).get_function("op")
            code = path.read_bytes()
        elif route == "ptx":
            path = folder / f"packed_{idx}.ptx"
            src = PTX.replace("OPCODE", src)
            path.write_text(src)
            code = src.encode()
            fn = cp.RawModule(path=str(path)).get_function("op")
        else:
            code = src.encode()
            fn = cp.RawKernel(src, "packed")
        for seed in (184, 125121, 631112):
            data = fixture(seed)
            buffers = [cp.asarray(v.copy()) for v in data]
            out = cp.asarray(np.full(258, 91, dtype=np.int32))
            fn((1,), (256,), (*buffers, out[1:-1]))
            for source, buf in zip(data, buffers, strict=True):
                np.testing.assert_array_equal(cp.asnumpy(buf), source)
            result = cp.asnumpy(out)
            np.testing.assert_array_equal(result[[0, -1]], [91, 91])
            np.testing.assert_array_equal(result[1:-1], reference(data, op, a, b))
            rows.append(dict(op=op, signed=a+b, route=route, seed=seed,
                             code=hashlib.sha256(code).hexdigest(),
                             inputs=hashlib.sha256(data.tobytes()).hexdigest(),
                             output=hashlib.sha256(result.tobytes()).hexdigest()))
    return rows


def main(device, destination, binaries=False):
    import torch
    import os
    assert __debug__ and device in ("mps", "cuda")
    images = destination / "images" if binaries else None
    if images and device == "cuda":
        images.mkdir(exist_ok=True)
    prefix = "packed-sm89" if binaries else "packed"
    control = destination / f"{prefix}-cuda.json"
    with tempfile.TemporaryDirectory() as d, torch.inference_mode():
        if device == "cuda":
            import cupy as cp
            rows = run(cp, Path(d), images, assemble=True)
        else:
            import metalport
            from metalport import cupy_ops as cp
            from metalport.compiler import use_compiler
            assert os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] == "0"
            with use_compiler(), metalport.enable("mps"):
                rows = run(cp, Path(d), images)
            assert rows == json.loads(control.read_text())
    path = control if device == "cuda" else destination / f"{prefix}-{torch.__version__}.json"
    path.write_text(json.dumps(rows, indent=2) + "\n")
    print(path, len(rows))


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]), sys.argv[3:] == ["--cubin"])
