"""Original JIT, tuning decorators and callers without module-level demos."""

import ast
import importlib
import json
from pathlib import Path
import sys
import tempfile
import torch
import metalport
from metalport.compiler import use_compiler
from panel import source


@torch.inference_mode()
def main(out):
    names = dict(
        chunk_cumsum_kernel="chunk_global_cumsum_scalar",
        chunk_cumsum_vector="chunk_global_cumsum_vector",
        reversed_cumsum="chunk_global_reversed_cumsum_vector",
        reversed_cumsum_scalar="chunk_global_reversed_cumsum_scalar",
        square_matrix="square",
        softmax_triton1="softmax",
    )
    rows = []
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        for f, name in names.items():
            raw = source(f + ".py")
            (caller,) = [
                node
                for node in ast.parse(raw).body
                if isinstance(node, ast.FunctionDef) and node.name == name
            ]
            (root / ("pair_" + f + ".py")).write_text(
                "\n".join(raw.splitlines()[: caller.end_lineno]) + "\n"
            )
        sys.path.insert(0, directory)
        try:
            with (
                use_compiler(triton_blocks=True),
                metalport.enable("mps", root=root) as state,
            ):
                for f, name in names.items():
                    call = getattr(importlib.import_module("pair_" + f), name)
                    for n in [64, 128, 64]:
                        scan = "cumsum" in name
                        shape = (
                            (1, 2, n, 32)
                            if "vector" in name
                            else (1, 2, n)
                            if scan
                            else (3, n - 3)
                        )
                        x = torch.empty(shape).flatten()
                        x.copy_((torch.arange(x.numel()) % 19 - 8) / 64)
                        x = x.view(shape)
                        if scan:
                            ref = (
                                x.flip(2).cumsum(2).flip(2)
                                if "reversed" in name
                                else x.cumsum(2)
                            )
                        else:
                            ref = x.softmax(1) if name == "softmax" else x.square()
                        arg = x.to("mps")
                        value = call(arg).cpu()
                        assert torch.equal(arg.cpu(), x)
                        torch.testing.assert_close(value, ref, atol=3e-5, rtol=3e-5)
                        rows.append(
                            dict(
                                name=name,
                                shape=list(shape),
                                error=float((value - ref).abs().max()),
                            )
                        )
                    print(name, flush=True)
                stats = {
                    k: v for k, v in state.counts.items() if k.startswith("compiler/")
                }
                assert (
                    stats["compiler/tuning_hit"] == 4
                    and stats["compiler/triton_blocks_mps"] >= 18
                )
        finally:
            sys.path.remove(directory)
    Path(out).write_text(
        json.dumps(dict(torch=torch.__version__, rows=rows, stats=stats), indent=1)
        + "\n"
    )


if __name__ == "__main__":
    import os

    if not __debug__ or os.getenv("PYTORCH_ENABLE_MPS_FALLBACK") != "0":
        raise RuntimeError
    main(sys.argv[1])
