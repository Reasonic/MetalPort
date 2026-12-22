"""Compile only the pinned device definitions to NVIDIA CUDA artifacts."""

import json
import sys
import runpy
from program import rows, parse, execute, D, digest
from triton.compiler import ASTSource, compile
from triton.backends.compiler import GPUTarget
import triton

PRELUDE = """import triton
import triton.language as tl
from torch._inductor.runtime import triton_helpers
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
"""


def export(i, r):
    pointers, _ = parse(r)
    assert execute(r) == r["sizes"]
    dest = D / "jit"
    path = dest / f"op{i}.py"
    path.write_text(PRELUDE + r["src"])
    program = runpy.run_path(str(path))[r["name"]]
    sig = dict(
        zip(
            program.arg_names,
            ["*fp32"] * len(pointers) + ["i32", "constexpr"],
            strict=True,
        )
    )
    binary = compile(
        ASTSource(program, signature=sig, constexprs={"XBLOCK": 32}),
        target=GPUTarget("cuda", 89, 32),
        options=dict(num_warps=1, num_stages=1, ptx_version=85),
    )
    assert not binary.metadata.shared and not binary.metadata.global_scratch_size
    info = {}
    for key in ["ptx", "cubin", "llir"]:
        content = binary.asm[key]
        if isinstance(content, str):
            content = content.encode()
        (D / "images" / f"{i}.{key}").write_bytes(content)
        info[key] = digest(content)
    return info


if __name__ == "__main__":
    if not __debug__ or triton.__version__ != "3.5.1":
        raise RuntimeError("Expected Triton 3.5.1 and assertions")
    (D / "jit").mkdir(exist_ok=True)
    (D / "images").mkdir(exist_ok=True)
    with (D / "exports.jsonl").open("w") as f:
        for i, r in enumerate(rows()[: int(sys.argv[1])]):
            try:
                row = export(i, r)
            except Exception as exc:
                row = dict(error=str(exc)[-440:])
                if i < 4:
                    print(i, row, flush=True)
            print(json.dumps(dict(i=i, **row)), file=f, flush=True)
            if i % 100 == 99:
                print(i + 1, flush=True)
