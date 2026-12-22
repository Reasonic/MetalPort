"""Run pinned real callers with shared CPU-generated inputs and compare outputs."""

from contextlib import ExitStack
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import torch


@torch.inference_mode()
def exercise(kind, device, root, out):
    baseline = None
    if device == "mps":
        baseline = np.load(out / (kind + ".npz"), allow_pickle=False)
    arrays = {}
    rows = []

    def check(y, reference, tol):
        assert y.device.type == device
        z = y.cpu()
        torch.testing.assert_close(z.double(), reference.double(), rtol=tol, atol=tol)
        key = "y" + str(len(rows))
        arrays[key] = z.numpy()
        row = dict(
            shape=list(z.shape),
            vs_cpu=float((z.double() - reference.double()).abs().max()),
        )
        if baseline is not None:
            expected = torch.from_numpy(baseline[key])
            torch.testing.assert_close(z, expected, rtol=tol, atol=tol)
            row.update(
                vs_cuda=float((z - expected).abs().max()),
                exact=torch.equal(z, expected),
            )
        rows.append(row)

    sys.path.insert(0, str(root.resolve()))
    with ExitStack() as stack:
        if device == "mps":
            import metalport
            from metalport.compiler import use_compiler

            stack.enter_context(use_compiler(triton_blocks=True))
            state = stack.enter_context(metalport.enable("mps", root=root.resolve()))
        g = torch.Generator(device="cpu").manual_seed(395456)

        def sample(*shape):
            return torch.randn(shape, device="cpu", generator=g)

        if kind == "attn":
            import flash_attn

            assert len(flash_attn.result_gold) == 2
            for n, d in (
                (128, 16),
                (128, 32),
                (128, 64),
                (256, 32),
                (256, 64),
                (384, 32),
            ):
                for causal in (True, False):
                    cpu = [sample(1, 2, n, d).half() for _ in range(3)]
                    tensors = [t.to(device) for t in cpu]
                    y = flash_attn.flash_attn_triton(
                        *tensors, causal=causal, sm_scale=d**-0.5
                    )
                    expected = torch.nn.functional.scaled_dot_product_attention(
                        *[t.double() for t in cpu], is_causal=causal
                    )
                    check(y, expected, 0.002)
                    assert all(torch.equal(a, b.cpu()) for a, b in zip(cpu, tensors))
            source = root / "flash_attn.py"
        elif kind == "sort":
            import torchsort

            for b, n in ((1, 3), (3, 5), (2, 17), (4, 31), (7, 64), (11, 129)):
                for tied in (False, True):
                    x = sample(b, n)
                    if tied:
                        x = x.round()
                    w = sample(b, n)
                    grad = sample(b, n)
                    for mode in ("l2", "kl"):
                        for fn in (torchsort.soft_rank, torchsort.soft_sort):
                            check(
                                fn(x.to(device), regularization=mode),
                                fn(x, regularization=mode),
                                1e-5,
                            )
                        key = "isotonic_" + mode
                        ops = vars(torchsort.ops)
                        args = [x] if mode == "l2" else [x, w]
                        ref = ops[key]["cpu"](*args)
                        check(
                            ops[key]["cuda"](*(v.to(device) for v in args)), ref, 1e-5
                        )
                        op = ops[key + "_backward"]
                        args = [x, ref, grad]
                        check(
                            op["cuda"](*(v.to(device) for v in args)),
                            op["cpu"](*args),
                            1e-5,
                        )
            source = root / "torchsort/isotonic_cuda.cu"
        else:
            raise ValueError(kind)
        calls = dict(state.counts) if device == "mps" else {}
        if device == "cuda":
            np.savez(out / (kind + ".npz"), **arrays)
        else:
            assert len(baseline) == len(rows)
            if kind == "sort":
                assert calls["compiler/llvm_metal"] == 96
            else:
                assert calls["compiler/triton_blocks_mps"] >= 12
        item = dict(
            torch=torch.__version__,
            source=hashlib.sha256(source.read_bytes()).hexdigest(),
            rows=rows,
            calls=calls,
        )
        print(
            kind,
            device,
            len(rows),
            max(r["vs_cpu"] for r in rows),
            max(r.get("vs_cuda", 0) for r in rows),
        )
        (out / f"{kind}-{device}.json").write_text(json.dumps(item, indent=1) + "\n")


if __name__ == "__main__":
    torch.set_num_threads(1)
    exercise(sys.argv[1], sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4]))
