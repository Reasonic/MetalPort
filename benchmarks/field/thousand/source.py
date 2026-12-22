"""Emit equivalent scalar CUDA C++ and a tensor launch wrapper from the locked AST."""

import ast
from program import parse, execute, require, digest

BINARY = {
    ast.Add: "+",
    ast.Sub: "-",
    ast.Mult: "*",
    ast.Div: "/",
    ast.FloorDiv: "/",
    ast.Mod: "%",
    ast.Gt: ">",
    ast.GtE: ">=",
    ast.Lt: "<",
    ast.LtE: "<=",
    ast.Eq: "==",
    ast.NotEq: "!=",
}
MATH = {
    "tl_math.exp": "expf",
    "tl_math.abs": "fabsf",
    "libdevice.sqrt": "sqrtf",
    "libdevice.rsqrt": "rsqrtf",
    "triton_helpers.maximum": "fmaxf",
    "triton_helpers.minimum": "fminf",
}


def expr(a, index=False):
    if isinstance(a, ast.Name):
        return a.id
    if isinstance(a, ast.Constant):
        return str(a.value) if index else repr(float(a.value)) + "f"
    if isinstance(a, ast.UnaryOp):
        return "(-" + expr(a.operand, index) + ")"
    if isinstance(a, ast.BinOp):
        return f"({expr(a.left, index)} {BINARY[type(a.op)]} {expr(a.right, index)})"
    if isinstance(a, ast.Compare):
        return f"({expr(a.left)} {BINARY[type(a.ops[0])]} {expr(a.comparators[0])})"
    fn = ast.unparse(a.func)
    if fn in ("tl.load", "tl.store"):
        ptr = a.args[0]
        value = f"{ptr.left.id}[{expr(ptr.right, True)}]"
        if fn == "tl.store":
            value += " = " + expr(a.args[1])
        return value
    args = list(map(expr, a.args))
    if fn == "tl.where":
        return f"({args[0]} ? {args[1]} : {args[2]})"
    if fn == "tl.sigmoid":
        return f"(1.0f / (1.0f + expf(-{args[0]})))"
    return MATH[fn] + "(" + ", ".join(args) + ")"


def code(i, r):
    names, body = parse(r)
    require(execute(r) == r["sizes"])
    ps = ", ".join(
        ("const " if k.startswith("in_ptr") else "") + "float* " + k for k in names
    )
    entry = f"kernel_{i}"
    lines = [
        f'extern "C" __global__ void {entry}({ps}, int n) {{',
        "int xindex=blockIdx.x*blockDim.x+threadIdx.x;",
        "if(xindex>=n)return;",
    ]
    for st in body:
        if isinstance(st, ast.Assign):
            k = st.targets[0].id
            lines.append(f"auto {k} = {expr(st.value, k.startswith('x'))};")
        else:
            lines.append(expr(st.value) + ";")
    device = "\n".join(lines + ["}"]) + "\n"
    output = next(x for x in names if "out" in x)
    signature = (
        f"void forward_{i}(" + ", ".join("torch::Tensor " + k for k in names) + ")"
    )
    args = ", ".join(k + ".data_ptr<float>()" for k in names)
    impl = (
        signature
        + "{\n"
        + f"int n={output}.numel();\n{entry}<<<(n+31)/32,32>>>({args},n);\n"
        + "}\n"
    )
    return entry, device, signature + ";", impl


def call(i, r, args, layout, device, cp, torch, state, G, contract):
    entry, kernel, decl, impl = code(i, r)
    options = ("--fmad=true",) if contract else ()
    if layout == "extension":
        fn = f"forward_{i}"
        if device == "cuda":
            op = getattr(torch.ops.mp_thousand, fn)
        else:
            from metalport.extension_ops import load_inline

            op = getattr(
                load_inline(
                    f"paired_{i}",
                    decl,
                    kernel + impl,
                    functions=[fn],
                    extra_cuda_cflags=list(options),
                ),
                fn,
            )
        vec = [torch.from_numpy(x.copy()).to(device) for x in args]
        if device == "mps":
            before = state.counts["compiler/llvm_metal"]
        op(*(v[G:-G] for v in vec))
        if device == "mps":
            require(state.counts["compiler/llvm_metal"] == before + 1)
        return [v.cpu().numpy() for v in vec], dict(
            image=digest((kernel + decl + impl).encode())
        )
    require(layout == "source")
    op = cp.RawKernel(kernel, entry, options=options)
    vec = [cp.asarray(v.copy()) for v in args]
    import numpy as np

    if device == "mps":
        before = state.counts["compiler/llvm_metal"]
    op(((r["n"] + 31) // 32,), (32,), (*[v[G:-G] for v in vec], np.int32(r["n"])))
    if device == "mps":
        require(state.counts["compiler/llvm_metal"] == before + 1)
    return [cp.asnumpy(v) for v in vec], dict(image=digest(kernel.encode()))


def build(start, stop, panel, contract):
    """Batch independent tensor bindings into a local PyTorch operator library."""
    import subprocess
    import torch
    from pathlib import Path
    from program import D

    root = D / ("tensor_fused" if contract else "tensor")
    root.mkdir(exist_ok=True)
    target = root / f"batch_{start}_{stop}.so"
    inc = Path(torch.__file__).parent
    kernels = ["#include <ATen/core/Tensor.h>", "namespace torch {using at::Tensor;}"]
    bindings = ["#include <torch/library.h>", "namespace torch {using at::Tensor;}"]
    ops = []
    for i in range(start, stop):
        _, kernel, decl, impl = code(i, panel[i])
        kernels.extend((kernel, impl))
        bindings.append(decl)
        ops.append(f'm.def("forward_{i}", &forward_{i});')
    bindings += ["TORCH_LIBRARY_FRAGMENT(mp_thousand, m) {", *ops, "}"]
    cu = target.with_suffix(".cu")
    cpp = target.with_suffix(".cpp")
    cu.write_text("\n".join(kernels))
    cpp.write_text("\n".join(bindings))
    stamp = target.with_suffix(".sha256")
    sha = digest(cu.read_bytes() + cpp.read_bytes() + torch.__version__.encode())
    if not stamp.exists() or stamp.read_text() != sha or not target.exists():
        subprocess.run(
            [
                "nvcc",
                "-std=c++17",
                "-arch=sm_89",
                *(["--fmad=true"] if contract else []),
                "-shared",
                "-Xcompiler=-fPIC",
                f"-I{inc}/include",
                f"-L{inc}/lib",
                f"-D_GLIBCXX_USE_CXX11_ABI={int(torch._C._GLIBCXX_USE_CXX11_ABI)}",
                str(cu),
                str(cpp),
                "-ltorch_cpu",
                "-lc10",
                "-o",
                str(target),
            ],
            check=True,
        )
        stamp.write_text(sha)
    torch.ops.load_library(str(target.resolve()))
