"""Exercise unedited fused attention callers and an independent FP64 control."""

import sys

import torch

import metalport
from metalport.compiler import use_compiler
from metalport.runtime import Unsupported

from . import ROOT, save, source


@torch.inference_mode()
def main(path):
    for name in (
        "flash_example.py",
        "flash_attn.py",
        "matrix_reduction.py",
        "main.cpp",
        "flash.cu",
    ):
        source(name)
    torch.manual_seed(352)
    sys.path.insert(0, str(ROOT))
    rows = []
    with use_compiler(triton_blocks=True), metalport.enable("mps", root=ROOT) as r:
        import flash_attn
        import flash_example
        import matrix_reduction

        from metalport.extension_ops import load

        minimal = load(
            name="minimal_attn",
            sources=[str(ROOT / "main.cpp"), str(ROOT / "flash.cu")],
            extra_cuda_cflags=["-O2"],
        )
        assert len(flash_attn.result_gold) == 2
        assert list(matrix_reduction.result_gold.values()) == ["passed"] * 4, (
            matrix_reduction.result_gold
        )
        for label, fn in [
            ("inline", flash_example.ModelNew()),
            ("project", minimal.forward),
            ("triton", flash_attn.flash_attn_triton),
        ]:
            tri = label == "triton"
            for seq, d in [(128, 16), (128, 32), (128, 64), (256, 32)]:
                for causal in [False, True] if tri else [False]:
                    dtype = torch.float16 if tri else torch.float32
                    original = [torch.randn(1, 2, seq, d).to(dtype) for _ in range(3)]
                    x = [v.to("mps") for v in original]
                    got = fn(*x, causal=causal, sm_scale=d**-0.5) if tri else fn(*x)
                    ref = torch.nn.functional.scaled_dot_product_attention(
                        *[v.double() for v in original], is_causal=causal
                    )
                    assert (
                        got.is_mps
                        and got.dtype == dtype
                        and all(torch.equal(t.cpu(), v) for t, v in zip(x, original))
                    )
                    out = got.cpu().double()
                    tol = 0.002 if tri else 1e-5
                    torch.testing.assert_close(out, ref, atol=tol, rtol=tol)
                    rows.append(
                        dict(
                            mode=label,
                            n=seq,
                            d=d,
                            causal=causal,
                            max_abs=float((out - ref).abs().max()),
                        )
                    )
        bad = torch.ones(1, 1, 127, 32, dtype=torch.float16, device="mps")
        try:
            flash_attn.flash_attn_triton(bad, bad, bad)
        except Unsupported:
            pass
        else:
            raise AssertionError("Unchecked partial tile")
        counts = dict(r.counts)
        assert (
            counts["compiler/llvm_metal"] == 8
            and counts["compiler/triton_blocks_mps"] == 14
        )
    save(path, rows=rows, calls=counts, partial_rejected=True, unchecked_llvm=False)


if __name__ == "__main__":
    main(sys.argv[1])
