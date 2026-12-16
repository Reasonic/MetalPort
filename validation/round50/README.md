# Row and column tiling in SwiGLU

Reuse the pinned [Liger archive](../round49/README.md), [competitor checkouts](../round20/README.md) and the [round 49 runtime](../../evidence/round49/results.json) at `.cache/round50/before/metalport`. The [runner](measure.py) extracts four unchanged decorated kernels and a pure device helper from [swiglu.py](https://github.com/linkedin/Liger-Kernel/blob/b7d2917956cfdd0a5a047c472506cecc9f61b86b/src/liger_kernel/ops/swiglu.py). It invokes both launch layouts directly. The host architecture selector, distributed wrappers and fused gate/up variants are outside the test.

```sh
mkdir -p .cache/round50 outputs/round50 evidence/round50
export PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1
PYTHONPATH=.cache/round50/before python -B validation/round50/measure.py before
for mode in source dynamic mpsify TorchDevice; do
  python -B validation/round50/measure.py "$mode"
done
PYTHONPATH=.cache/wan-mlx:.cache/t2v-env:. python -B -m unittest discover -s tests -v > outputs/round50/tests.log 2>&1
python -B validation/round50/score.py
```

A runtime FP32 scale of 0, −0.5, 1 or 1.25 is used for widths 1, 127, 1,025 and 8,193 respectively. Check the same inputs as a single program per row and a 2D grid of 256-column programs. Reset both input buffers outside timing because backward writes both in place. The first and last outputs must match native PyTorch MPS exactly and pass a relative L2 bound of 0.002 against an independent FP64 formula with the declared intermediate and output casts. Each first call is separate from eight alternating synchronized measurements. These are inference-time kernel checks. [Safety tests](../../tests/test_tiled_rows.py) and [evidence](../../evidence/round50/results.json).
