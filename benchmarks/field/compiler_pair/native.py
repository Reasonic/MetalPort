"""Launch the same Triton specialization on CUDA and through MetalPort LLVM."""

import ast
import gzip
import json
import os
from pathlib import Path
import sys
import torch
import numpy as np
from panel import LOCK, D, triton_body, sha, fingerprint, inputs, check, jit


def upstream(fn, file, name, grid, vals):
    import triton
    from triton.compiler import ASTSource, compile
    from triton.backends.compiler import GPUTarget

    assert triton.__version__ == "3.5.1"
    signature = {}
    constants = {}
    node = ast.parse(triton_body(file, name)).body[0]
    for arg, v in zip(node.args.args, vals, strict=True):
        if arg.annotation and ast.unparse(arg.annotation) == "tl.constexpr":
            signature[arg.arg] = "constexpr"
            constants[arg.arg] = v
        else:
            signature[arg.arg] = (
                "*fp32" if torch.is_tensor(v) else "i32" if type(v) is int else "fp32"
            )
    binary = compile(
        ASTSource(fn, signature=signature, constexprs=constants),
        target=GPUTarget("cuda", 89, 32),
        options=dict(num_warps=1, num_stages=3, enable_fp_fusion=True),
    )
    assert binary.metadata.global_scratch_size == 0
    binary[grid + (1,) * (3 - len(grid))](*vals)
    return dict(
        version=triton.__version__,
        args=list(signature.items()),
        name=name,
        constants=constants,
        warps=1,
        shared=binary.metadata.shared,
        llvm=binary.asm["llir"],
        fusion=True,
        stages=3,
        digest=LOCK[file]["sha256"],
    )


@torch.inference_mode()
def run(device, dest):
    cuda = device == "cuda"
    archive = D / "llvm.json.gz"
    if cuda:
        exports = {}
    else:
        from metalport.compiler import TritonKernel

        assert device == "mps" and os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] == "0"
        exports = json.loads(gzip.decompress(archive.read_bytes()))
    controls = np.load(D / "U02.npz", allow_pickle=False)
    rows = []
    for file, spec in LOCK.items():
        if not file.endswith(".py"):
            continue
        for name, group in spec["entries"].items():
            if cuda:
                fn = jit(file, name, device)
            for step in range(4):
                index = file + "_" + name + str(step)
                grid, args, ref = inputs(
                    file,
                    name,
                    step,
                    np.random.default_rng(int(sha(index.encode())[:8], 16)),
                )
                row = dict(
                    file=file,
                    name=name,
                    group=group,
                    step=step,
                    inputs=fingerprint(args),
                )
                assert controls[index].item() == row["inputs"]
                values = [
                    torch.from_numpy(v).to(device) if isinstance(v, np.ndarray) else v
                    for v in args
                ]
                phase = "build"
                try:
                    if cuda:
                        exports[index] = upstream(fn, file, name, grid, values)
                    else:
                        entry = exports[index]
                        assert (
                            entry["digest"] == spec["sha256"] and entry["name"] == name
                        )
                        compiled = TritonKernel(entry)
                        phase = "launch"
                        compiled[grid](*values)
                    got = [v.cpu().numpy() if torch.is_tensor(v) else v for v in values]
                    phase = "comparison"
                    row.update(check(args, got, ref, controls, index, "mps"))
                except Exception as exc:
                    if cuda:
                        raise
                    row.update(
                        phase=phase, error=f"{type(exc).__name__} {str(exc)[:220]}"
                    )
                rows.append(row)
            print(
                name,
                sum("error" not in x for x in rows[-4:]),
                next((x["error"] for x in rows[-4:] if "error" in x), ""),
                flush=True,
            )
    blob = (
        gzip.compress(json.dumps(exports).encode(), mtime=0)
        if cuda
        else archive.read_bytes()
    )
    if cuda:
        archive.write_bytes(blob)
    Path(dest).write_text(
        json.dumps(
            dict(torch=torch.__version__, device=device, archive=sha(blob), rows=rows),
            indent=1,
        )
        + "\n"
    )
    if any("error" in r for r in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError
    run(*sys.argv[1:])
