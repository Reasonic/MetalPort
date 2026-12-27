"""Rectangular attention with retained reduction axes, compared with CUDA and FP64."""
import ast
from pathlib import Path
import json
import os
import sys
import numpy as np
import torch
from tiles import launch


@torch.inference_mode()
def run(device, path):
    assert __debug__ and device in ("cuda", "mps")
    if device == "cuda":
        from edge_kernel import retained_attention as fn
    else:
        from metalport.compiler.block_ops import BlockKernel
        assert os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] == "0"
        source = Path(__file__).with_name("edge_kernel.py").read_text()
        fn = BlockKernel(next(n for n in ast.parse(source).body
                              if isinstance(n, ast.FunctionDef) and n.name == "retained_attention"))
        ref = np.load(path / "retained.npz", allow_pickle=False)
    rows = []
    arrays = {}
    for m, n in [(1, 1), (13, 23), (16, 64), (17, 63), (65, 9)]:
        for d in (16, 32, 64):
            for causal in (False, True):
                case = ("edge", m, n, d, causal, False)
                key = str(len(rows))
                ((actual, cpu), (guards, expected)), inputs = launch(
                    fn, 811 + len(rows), case, device)
                np.testing.assert_array_equal(guards, expected)
                np.testing.assert_allclose(actual, cpu, rtol=2e-5, atol=2e-5, equal_nan=False)
                arrays[key] = actual
                row = dict(shape=case[1:5], inputs=inputs, cpu=float(abs(actual - cpu).max()))
                if device == "mps":
                    assert inputs == str(ref[key + "_digest"])
                    np.testing.assert_allclose(actual, ref[key], rtol=2e-5, atol=2e-5, equal_nan=False)
                    row["cuda"] = float(abs(actual - ref[key]).max())
                else:
                    arrays[key + "_digest"] = inputs
                rows.append(row)
    if device == "cuda":
        np.savez_compressed(path / "retained.npz", **arrays)
    file = path / ("retained-" + device + "-" + torch.__version__ + ".json")
    file.write_text(json.dumps(rows, indent=2) + "\n")
    print(file, len(rows), max(r["cpu"] for r in rows))


if __name__ == "__main__":
    run(sys.argv[1], Path(sys.argv[2]))
