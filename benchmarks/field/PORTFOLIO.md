# 50 compatibility checks across six areas

On an Apple M5, **50 checks that failed on commit `a9dcd66` passed on both tested PyTorch builds**. Seven pretrained vision classifiers also went from rejected graph captures to exact replay. This measures compatibility and correctness. No speedup was measured.

Each round covers a different failing test or operation. Related fixes were implemented together. Four regression tests failed initially on PyTorch 2.14.0. The next 46 cases were selected for missing functionality on 2.9.1, rotating between areas. The [case ledger](../../evidence/field/portfolio.json) lists each starting failure, final checks, runtime fingerprints and checkpoint hashes. This is a development panel, so 50/50 cannot estimate coverage on unseen applications.

| Area | Cases | What passed |
| --- | ---: | --- |
| U11 · Replay | 14 | Fixed-shape ATen reductions, pooling, log-softmax, flip, roll, pixel shuffle and unshuffle, nearest upsampling. Three changed inputs per operation with zero tolerance and one Python call. |
| U04 · CuPy | 12 | Stack, squeeze, swapaxes, moveaxis, ravel, repeat, tile, argmax, argmin, cumsum, matmul and broadcast_to. Compared with NumPy, including tied extrema. |
| U07 · Attention | 10 | Eight score modifiers plus clamp gradients and dense FP32 attention. |
| U01 · CUDA | 6 | FP32 sinhf, coshf, asinhf, atanhf, acoshf and expm1f on Metal. |
| U17 · PTX | 6 | Approximate FP32 log2, tanh, sin, cos, reciprocal square root and reciprocal. NVIDIA ptxas 12.6.85 accepted all six test programs for SM89. |
| P09 · FP8 | 2 | Rounding and full encoding checks for the installed Torch build. |

The attention checks use atan, asinh, log10, reciprocal, expm1, leaky ReLU, ELU and softsign. They compare outputs and Q, K and V gradients with CPU PyTorch for equal and grouped heads. The output tolerances are 2e-5 absolute and relative, with 3e-5 for gradients. The CUDA and PTX checks run three sizes on the LLVM-to-Metal backend with absolute tolerance 1e-6 and relative tolerance 3e-6. Approximate instructions are compared with CPU math on finite values. No NVIDIA GPU was used.

## Full classifier replay

The [model runner](portfolio_models.py) loaded official torchvision weights and captured each evaluation model without editing the model. Three seeded random images of shape 1 × 3 × 224 × 224 were used for each model and build. For all 42 calls, all 1,000 output logits matched eager MPS exactly. Each captured Python forward ran once. This test measures equivalence on changed inputs at one shape.

| Pretrained model | Starting capture on 2.9.1 | 2.9.1 | 2.14.0 |
| --- | --- | ---: | ---: |
| SqueezeNet 1.1 | Rejected in-place ReLU | 3/3 | 3/3 |
| MobileNet V2 | Rejected batch normalization | 3/3 | 3/3 |
| ShuffleNet V2 ×0.5 | Rejected batch normalization | 3/3 | 3/3 |
| MNASNet 0.5 | Rejected batch normalization | 3/3 | 3/3 |
| ResNet-18 | Rejected batch normalization | 3/3 | 3/3 |
| EfficientNet B0 | Rejected batch normalization | 3/3 | 3/3 |
| MobileNet V3 Small | Rejected batch normalization | 3/3 | 3/3 |

The integration runs uncovered additional requirements. Only temporary activations can use the new in-place path. Batch normalization must use stored statistics and evaluation dropout preserves identity. Training dropout, mutable batch statistics and in-place activation of external inputs are rejected. These restrictions are covered by the [regression tests](../../tests/test_portfolio.py).

## Version differences and remaining limits

- MetalPort checks the installed Torch E4M3FN overflow conversion and clamp boundary gradient once. On the two builds tested, overflow produced NaN on 2.9.1 and saturated on 2.14.0. The derivative at the clamp limits was one on 2.9.1 and zero on 2.14.0.
- The split FP32 dense attention route remains enabled on 2.9.x. Other versions use native MPS SDPA for those shapes to preserve reduction order. Check `attention/dense_fp32_native` in the execution report. Performance may differ.
- CuPy support is scoped to resident arrays, checked dtypes, uniform repeats, C-order flattening and selected options. Arbitrary output buffers and implicit mixed-dtype promotion remain unsupported.
- These checks extend fixed ATen replay and textual PTX. The [199/200 CuPy source](../cupy/RESTORED.md) and [21/400 standalone machine-code](BINARY.md) counts are unchanged.

## Reproduce

Use the optional compiler, matching torchvision and PyTorch packages and an MPS device. The tests used macOS 26.6.2 and paired Python 3.13.9 with PyTorch 2.9.1, then Python 3.12.11 with PyTorch 2.14.0. Run from the repository root in each environment.

```sh
export PYTORCH_ENABLE_MPS_FALLBACK=0
export PYTHONPATH="$PWD/tests:$PWD:$PYTHONPATH"
mkdir -p outputs/portfolio
python -m benchmarks.field.portfolio outputs/portfolio/operators.json
python -m benchmarks.field.portfolio outputs/portfolio/regressions.json --regressions
python -m benchmarks.field.portfolio_models outputs/portfolio/models.json --fetch
python -m unittest discover -s tests
python -m benchmarks.field.verify_portfolio
```

The model runner checks file hashes before loading weights. Omit `--fetch` with a populated cache. Pass `--items U07 U11` to the [operator runner](portfolio.py) to limit a rerun. The final command audits the checked-in ledger offline. It does not repeat execution.

For a baseline, keep the runners from this checkout and prepend the MetalPort package root from commit `a9dcd66` to `PYTHONPATH` with `PYTHONSAFEPATH=1`. The runners save results even when a baseline case fails.

The installed wheel passed **880 tests with one skip** on 2.9.1 and **845 tests with 36 skips** on 2.14.0. Both suites had zero failures. The skips include version-specific stream, Transformers and optional video environment tests.
