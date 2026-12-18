"""Cross-check distinct compatibility gaps identified in the three-expert review."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import torch
from torch.nn import functional as F
from torch.export import Dim

from benchmarks.compatibility.export import IMAGE, SHA
from metalport import cupy_ops as cp
from metalport.benchmark import runtime_info
from metalport.compiler import compile_triton, use_compiler
from metalport.compiler.extension import resolve
from metalport.graph import capture_dynamic, capture_with_backend
from metalport.runtime import session

PAIRS = {
    "topk": lambda x: torch.topk(x, 3, dim=-1),
    "sort": lambda x: torch.sort(x, dim=1, descending=True, stable=True),
    "max": lambda x: torch.max(x, dim=2),
    "min": lambda x: torch.min(x, dim=-1, keepdim=True),
    "cummax": lambda x: torch.cummax(x, dim=1),
    "cummin": lambda x: torch.cummin(x, dim=-1),
    "var_mean": lambda x: torch.var_mean(x, dim=2, correction=0),
    "std_mean": lambda x: torch.std_mean(x, dim=1, keepdim=True, correction=1),
    "aminmax": lambda x: torch.aminmax(x, dim=1),
}
SCORES = {
    "atan": lambda x, y: torch.atan(x + y),
    "asinh": lambda x, y: torch.asinh(x + y),
    "log10": lambda x, y: torch.log10(1 + (x - y).square()),
    "reciprocal": lambda x, y: (1 + (x + y).square()).reciprocal(),
    "expm1": lambda x, y: torch.expm1((x + y) * 0.25),
    "upper": lambda x, y: torch.clamp(x + y, max=0.375),
    "lower": lambda x, y: (x - y).clamp_min(-0.75),
    "add_alpha": lambda x, y: torch.add(x, y, alpha=-0.375),
    "sub_alpha": lambda x, y: torch.sub(x, y, alpha=0.125),
    "elu": lambda x, y: F.elu(x + y, alpha=0.5),
}
EXTENSIONS = ("relu", "sigmoid", "tanh", "exp", "log", "abs", "rsqrt")
CUDA = {
    "__cosf": torch.cos,
    "__logf": torch.log,
    "__log2f": torch.log2,
    "__log10f": torch.log10,
}
BITS = ("popc.b32", "popc.b64", "brev.b32", "brev.b64", "clz.b32")
TRITON = {
    "conditional": ("3 if 2 < 5 else 4", 3),
    "chained": ("8 if 2 <= 3 < 5 else 7", 8),
    "logical": ("9 if (True and False) or True else 11", 9),
    "invert": ("(~3) & 15", 12),
    "not": ("13 if not False else 17", 13),
}
MASKS = {
    "threshold": lambda m, x, y: m.where(x >= 0.25, x, y),
    "interval": lambda m, x, y: m.where(m.logical_and(-0.5 < x, x <= 1.25), x, y),
    "difference": lambda m, x, y: m.where(m.logical_or(x != y, x < 0.0), x, y),
    "finite": lambda m, x, y: m.where(m.isfinite(x), x, y),
    "invalid": lambda m, x, y: m.where(
        m.logical_not(m.logical_or(m.isnan(x), m.isinf(x))), x, y
    ),
}


def replay(name):
    op = PAIRS[name]
    x = torch.randn(2, 5, 17, device="mps")
    g, y = capture_with_backend("aten", op, x)
    assert len(y) == 2
    addresses = [t.data_ptr() for t in y]
    for tie in (False, True, False):
        x.normal_()
        if tie:
            x.round_()
        g.replay()
        assert addresses == [t.data_ptr() for t in y]
        for a, b in zip(y, op(x), strict=True):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
    return 3


class Score(torch.nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, q, k, v, bias, mask):
        raw = (q @ k.transpose(-2, -1)) * 0.125
        score = self.fn(raw, bias).masked_fill(~mask, -torch.inf)
        return score.softmax(-1) @ v


def inputs(b, m, n):
    q, k, v = [
        torch.randn(b, 3, s, d, device="mps") for s, d in [(m, 32), (n, 32), (n, 16)]
    ]
    bias = torch.randn(1, 3, m, n, device="mps") * 0.1
    mask = torch.rand(b, 1, 1, n, device="mps") > 0.25
    mask[..., 0] = True
    return q, k, v, bias, mask


def attention(name):
    model = Score(SCORES[name]).eval()
    b, m, n = (
        Dim("batch", min=1, max=4),
        Dim("queries", min=3, max=128),
        Dim("keys", min=4, max=512),
    )
    shapes = ({0: b, 2: m}, {0: b, 2: n}, {0: b, 2: n}, {2: m, 3: n}, {0: b, 3: n})
    g = capture_dynamic(model, inputs(2, 7, 19), shapes, fuse_attention=True)
    assert g.fusions == 1
    assert not any(
        node.target in (torch.ops.aten.softmax.int, torch.ops.aten.matmul.default)
        for node in g.program.graph.nodes
    )
    with session("mps") as counts:
        for dims in ((1, 3, 4), (3, 19, 121), (2, 7, 512)):
            args = inputs(*dims)
            if dims[0] == 3:
                args[-1][1].zero_()
            ref = model(*args)
            actual = g.replay(*args)
            torch.testing.assert_close(
                actual, ref, rtol=2e-5, atol=4e-6, equal_nan=True
            )
        assert counts["compiler/fused_region"] == g.replays == 3
    return 3


def extension(name):
    host = 'torch::Tensor run(torch::Tensor); PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("run",&run);}'
    cu = """
__global__ void shift(const float* x,float* y,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) y[i]=x[i]*2+1;
}
torch::Tensor run(torch::Tensor x){
    auto a=x.OP();
    auto y=torch::empty_like(a);
    int n=a.numel();
    shift<<<(n+31)/32,32>>>(a.data_ptr<float>(),y.data_ptr<float>(),n);
    return y;
}
"""
    with session("mps") as state:
        op = resolve(host, cu.replace("OP", name), None, {}).run
        for n in (7, 65, 191):
            x = torch.linspace(-1, 1, n + 3)
            if name in ("log", "rsqrt"):
                x = x.abs() + 0.125
            dev = x.to("mps")
            result = op(dev[3:])
            torch.testing.assert_close(
                result.cpu(), getattr(torch, name)(x[3:]) * 2 + 1, rtol=3e-6, atol=1e-6
            )
            assert result.is_mps and torch.equal(x, dev.cpu())
        assert state["compiler/llvm_metal"] == 3
    return 3


def cuda(name):
    src = (
        'extern "C" __global__ void op(const float *x, float *y) { int i=threadIdx.x; y[i]='
        + name
        + "(x[i]); }"
    )
    with session("mps") as state, use_compiler():
        op = cp.RawKernel(src, "op")
        for n in (3, 31, 129):
            x = torch.linspace(-2, 2, n)
            if name != "__cosf":
                x = x.abs() + 0.25
            a = cp.asarray(x.to("mps"))
            y = cp.zeros_like(a)
            op((1,), (n,), (a, y))
            torch.testing.assert_close(
                torch.from_numpy(cp.asnumpy(y)), CUDA[name](x), rtol=3e-6, atol=1e-6
            )
        assert state["compiler/llvm_metal"] == 3
    return 3


def assembly(key):
    width = int(key[-2:])
    out = width if key.startswith("brev") else 32
    return f""".version 8.5
.target sm_89
.address_size 64
.visible .entry bits(.param .u64 src, .param .u64 dst)
{{
.reg .b32 %r<2>;
.reg .b64 %d<8>;
.reg .b{width} %x<2>;
.reg .b{out} %y<2>;
ld.param.u64 %d1, [src];
ld.param.u64 %d2, [dst];
mov.u32 %r1, %tid.x;
cvta.to.global.u64 %d3, %d1;
cvta.to.global.u64 %d4, %d2;
mul.wide.u32 %d5, %r1, {width // 8};
mul.wide.u32 %d6, %r1, {out // 8};
add.s64 %d3, %d3, %d5;
add.s64 %d4, %d4, %d6;
ld.global.u{width} %x1, [%d3];
{key} %y1, %x1;
st.global.u{out} [%d4], %y1;
ret;
}}
"""


def bits(key):
    width = int(key[-2:])
    kind = np.int64 if width == 64 else np.int32
    output = kind if key.startswith("brev") else np.int32
    mask = (1 << width) - 1

    def ref(x):
        x = int(x) & mask
        if key.startswith("popc"):
            return x.bit_count()
        if key.startswith("clz"):
            return width - x.bit_length()
        y = int(f"{x:0{width}b}"[::-1], 2)
        return y - (mask + 1) if y > mask // 2 else y

    with tempfile.TemporaryDirectory() as tmp, session("mps") as state, use_compiler():
        path = Path(tmp) / "op.ptx"
        path.write_text(assembly(key))
        op = cp.RawModule(path=str(path)).get_function("bits")
        rng = np.random.default_rng(231)
        for n in (9, 131):
            data = rng.integers(
                np.iinfo(kind).min, np.iinfo(kind).max, size=n, dtype=kind
            )
            data[:5] = [0, 1, -1, -(1 << (width - 1)), mask // 2]
            out = cp.zeros(n, dtype=output)
            op((1,), (n,), (cp.asarray(data), out))
            np.testing.assert_array_equal(cp.asnumpy(out), [ref(i) for i in data])
        assert state["compiler/llvm_metal"] == 2
    return 2


def arrays(key):
    fn = MASKS[key]
    with session("mps"), use_compiler():
        for dtype in (np.float16, np.float32):
            x = np.linspace(-2, 2, 33).astype(dtype).reshape(3, 11)
            y = np.zeros((1, 11), dtype=dtype)
            if key in ("finite", "invalid"):
                x[0, :3] = [np.nan, np.inf, -np.inf]
            result = fn(cp, cp.asarray(x), cp.asarray(y))
            assert result.device.type == "mps"
            np.testing.assert_array_equal(cp.asnumpy(result), fn(np, x, y))
    return 2


def worker():
    (wheel,) = Path(".cache/conformance").glob("triton-3.5.1-*.whl")
    assert hashlib.sha256(wheel.read_bytes()).hexdigest() == SHA
    import metalport.compiler

    script = Path(metalport.compiler.__file__).resolve().with_name("triton_export.py")
    return [
        "docker",
        "run",
        "--rm",
        "--network",
        "none",
        "--pull",
        "never",
        "--platform",
        "linux/amd64",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--memory=4g",
        "--pids-limit=128",
        "-v",
        f"{wheel.resolve()}:/{wheel.name}:ro",
        "-v",
        f"{script}:/worker.py:ro",
        "-i",
        IMAGE,
        "sh",
        "-ec",
        "python -m pip install --no-index --no-deps --no-cache-dir -q /triton-*.whl >&2; python /worker.py",
    ]


def triton(key):
    expression, scale = TRITON[key]
    source = """import triton
import triton.language as tl
GAIN = tl.constexpr(EXPRESSION)
@triton.jit
def affine(x, out, n, BLOCK: tl.constexpr = 128):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x_i = tl.load(x + i, mask=i < n, other=0.0)
    tl.store(out + i, x_i * GAIN + 1.0, mask=i < n)
"""
    with session("mps") as state, tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "affine.py"
        p.write_text(source.replace("EXPRESSION", expression))
        op = compile_triton(p, "affine", command=worker())
        for n in (17, 253):
            x = torch.arange(n, dtype=torch.float32, device="mps")
            out = torch.empty_like(x)
            op[((n + 127) // 128,)](x, out, n)
            torch.testing.assert_close(
                out.cpu(), torch.arange(n).float() * scale + 1, rtol=0, atol=0
            )
        assert state["compiler/llvm_metal"] == 2
    return 2


GROUPS = [
    ("U11", PAIRS, replay),
    ("U07", SCORES, attention),
    ("U03", EXTENSIONS, extension),
    ("U17", BITS, bits),
    ("U04", MASKS, arrays),
    ("U01", CUDA, cuda),
    ("U02", TRITON, triton),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--items", nargs="+")
    args = parser.parse_args()
    if (
        not __debug__
        or not torch.backends.mps.is_available()
        or os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") != "0"
    ):
        parser.error("Requires assertions and MPS without implicit fallback")
    torch.set_num_threads(1)
    data = dict(software=runtime_info(torch), implicit_fallback=False, rows=[])
    with torch.inference_mode():
        for j in range(max(len(keys) for _, keys, _ in GROUPS)):
            for item, keys, fn in GROUPS:
                if j >= len(keys):
                    continue
                key = list(keys)[j]
                name = f"{item}/{key}"
                if args.items and item not in args.items and name not in args.items:
                    continue
                torch.manual_seed(570 + j)
                try:
                    count = fn(key)
                    row = dict(name=name, checks=count)
                except Exception as exc:
                    row = dict(
                        name=name,
                        error=type(exc).__name__,
                        detail=str(exc).strip()[:450],
                    )
                data["rows"].append(row)
                print(
                    name,
                    row.get("error", "pass"),
                    row.get("detail", "")[:135],
                    flush=True,
                )
    args.output.write_text(json.dumps(data, indent=2) + "\n")
    if not data["rows"] or any("error" in row for row in data["rows"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
