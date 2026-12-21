"""Check a previously unseen optional CUDA factory and two sparse kernels."""

import argparse, json, sys, hashlib
from pathlib import Path
import torch
import metalport
from metalport.compiler import use_compiler


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    root = args.root.resolve()
    sys.path.insert(0, str(root))
    torch.set_num_threads(1)
    torch.manual_seed(22104)
    rows = []
    with use_compiler(), metalport.enable("mps", root=root) as state:
        import fast_transformers.sparse_product as sp

        src = Path(sp.__file__).resolve()
        assert src.is_relative_to(root)
        digests = {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in [root / "setup.py", src, *sorted(src.parent.glob("*cuda.cu"))]
        }
        for B, H, n, m, d, k in [
            (1, 2, 7, 7, 8, 4),
            (1, 2, 16, 16, 8, 4),
            (1, 2, 32, 32, 8, 4),
            (2, 3, 13, 21, 16, 5),
            (1, 3, 19, 32, 32, 8),
            (2, 2, 9, 23, 24, 3),
        ]:
            for repeat in range(3):
                q = torch.randn(B, H, n, d)
                kv = torch.randn(B, H, m, d)
                idx = torch.randint(m, (B, H, n, k))
                if repeat == 1:
                    idx.fill_(m - 1)
                if repeat == 2:
                    idx.zero_()
                dot = sp.sparse_dot_product(q, kv, idx)
                ref = sp.sparse_weighted_average(dot.softmax(-1), kv, idx)
                q, kv, idx = [x.to("mps") for x in [q, kv, idx]]
                scores = sp.sparse_dot_product(q, kv, idx)
                out = sp.sparse_weighted_average(scores.softmax(-1), kv, idx)
                errors = []
                for y, z in [(scores, dot), (out, ref)]:
                    assert y.is_mps
                    torch.testing.assert_close(y.cpu(), z, rtol=1e-5, atol=1e-5)
                    errors.append(float((y.cpu() - z).abs().max()))
                rows.append(
                    dict(shape=[B, H, n, m, d, k], repeat=repeat, errors=errors)
                )
        assert state.counts["compiler/llvm_metal"] == 2 * len(rows) == 36
        print(state.counts)
        args.dest.write_text(
            json.dumps(
                dict(
                    torch=torch.__version__,
                    files=digests,
                    counts=dict(state.counts),
                    rows=rows,
                ),
                indent=2,
            )
            + "\n"
        )


if __name__ == "__main__":
    main()
