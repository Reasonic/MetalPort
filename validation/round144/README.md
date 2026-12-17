# M5 compatibility checklist for rounds 144–173

**30 focused checks passed in both placement modes, from the checkout and the installed wheel.** The [previous wheel](../../evidence/round144/before.json) at `88e18de` rejected each of the ten test groups in source placement. Each group stops on its first failure, so a rejection does not tell us how far the other cases would have gone. The [new replay](../../evidence/round144/replay.json) records 120 results with implicit MPS fallback disabled.

**U03 remains partial.** Nineteen rows target extension loading and calls. We can now run every export of the pinned PV-CNN backend, plus selected BEVDepth, TorchSparse, PoinTr and Stable DreamFusion operators. We exercised those components directly with unedited upstream files. Whole pretrained pipelines, unrestricted C++ and NVIDIA numerical parity remain unverified.

## Checklist

Each round also passed **400/400** [fixed compiler cases](../../benchmarks/compatibility/README.md) with new input values, for 12,000 executions across ten development runtime hashes. The [seed ledger](../../evidence/round144/rounds.json) records the input seeds, suite counts, worst errors, runtime and report hashes. These are repeated regression cases. We used the focused checks during development, so they cannot estimate a success rate on arbitrary new repositories.

The table shows the number of input configurations per run and the largest recorded absolute error across all four replays. A check mark means all four passed their own controls. For a decoder, one configuration includes a padded batch, a prompt and two cache updates.

| Round | Area | Focus | Configs | Max error | Passed |
| ---: | --- | --- | ---: | ---: | :---: |
| 144 | U03 | PVCNN gather and scatter | 3 | 0 | ✓ |
| 145 | U03 | PVCNN grouped neighborhoods | 3 | 4.77e-07 | ✓ |
| 146 | U03 | PVCNN radius query | 3 | 0 | ✓ |
| 147 | U03 | PVCNN average voxelization | 3 | 2.38e-07 | ✓ |
| 148 | U03 | PVCNN trilinear devoxelization | 3 | 4.05e-06 | ✓ |
| 149 | U03 | PVCNN three-neighbor interpolation | 3 | 8.58e-06 | ✓ |
| 150 | U01 | PVCNN farthest-point sampling | 3 | 0 | ✓ |
| 151 | U03 | BEVDepth point pooling FP32 | 3 | 9.54e-07 | ✓ |
| 152 | U03 | BEVDepth depth and context pooling FP32 | 3 | 9.54e-07 | ✓ |
| 153 | U01 | BEVDepth point pooling FP16 | 3 | 0 | ✓ |
| 154 | U01 | BEVDepth depth and context pooling FP16 | 3 | 0 | ✓ |
| 155 | U04 | CuPy half atomic collisions and rollback | 6 | 0 | ✓ |
| 156 | U03 | TorchSparse half scatter and interpolation gradients | 3 | 0 | ✓ |
| 157 | U03 | PoinTr bidirectional Chamfer distance | 3 | 5.96e-07 | ✓ |
| 158 | U03 | PoinTr cubic feature sampling | 2 | 9.54e-07 | ✓ |
| 159 | U03 | PoinTr point gridding | 2 | 4.77e-07 | ✓ |
| 160 | U03 | PoinTr reverse gridding | 2 | 1.43e-06 | ✓ |
| 161 | U03 | Stable DreamFusion SH optional null output | 8 | 1.91e-06 | ✓ |
| 162 | U03 | Stable DreamFusion SH optional Jacobian | 4 | 4.77e-07 | ✓ |
| 163 | U03 | Stable DreamFusion SH backward contraction | 4 | 1.91e-06 | ✓ |
| 164 | U03 | Scalar constructors and mixed exports | 2 | 0 | ✓ |
| 165 | U03 | Tensor ownership and multiple const methods | 2 | 0 | ✓ |
| 166 | U03 | Instance isolation and session expiry | 1 | 0 | ✓ |
| 167 | U02 | Liger KL divergence | 2 | 4.47e-08 | ✓ |
| 168 | U02 | Liger scaled KL gradients | 2 | 0 | ✓ |
| 169 | U02 | Liger total variation and masked labels | 2 | 0 | ✓ |
| 170 | U07 | Cohere2 cached attention | 1 | 2.61e-08 | ✓ |
| 171 | U07 | SmolLM3 cached attention | 1 | 4.77e-07 | ✓ |
| 172 | U07 | Qwen3Moe cached attention | 1 | 4.17e-07 | ✓ |
| 173 | U07 | Exaone4 cached attention | 1 | 7.15e-07 | ✓ |

## What changed

- **144–150 · [PV-CNN](points.py)** loads the original JIT list of 13 C++ and CUDA files. Host support now includes numeric casts, scoped blocks, FP32 operations and log-based launch sizes. CPU references check feature values, indices and explicit gradients on 29, 129 and 513 points. [Farthest-point sampling](sampling.py) checks 79, 3,072 and 3,511 points. The last case deliberately puts a winner past the shared cache. A direct load can select the shared copy or read-only global input with separate bounds checks.
- **151–156 · [BEVDepth](bev.py)** exercises both forward pooling entry points, including the one named for training. [TorchSparse](sparse.py) now passes the FP16 scatter that round 141 rejected and the interpolation gradient. These half tests use exactly representable inputs to isolate lost updates from rounding order. A [controlled CuPy kernel](atomics.py) also checks 1,024 contending updates, the sorted old values, guard elements and rollback after an invalid write. FP16 updates use a compare-and-swap loop on the enclosing word.
- **157–160 · [PoinTr](completion.py)** uses legacy tensor allocation options and checked powers and cube roots for grid sizes. We compare the two directions of Chamfer distance, sampled features and voxel operations with CPU PyTorch, including explicit gradient checks.
- **161–163 · [Stable DreamFusion](harmonics.py)** uses its packaged spherical harmonics extension. The compiler specializes optional pointers and scalar arguments before lowering LLVM. A null pointer must have no remaining accesses. An independent double-precision recurrence supplies values for degrees 1–8 and autograd supplies Jacobians and gradient contractions for degrees 2–5.
- **164–166 · [Controlled C++ fixture](stateful/bindings.cpp)** mixes free functions with immutable pybind objects. [Tests](objects.py) check constructor types, tensor retention and release, isolated instances and session expiry. [Negative controls](../../tests/test_extension_round144.py) reject side effects, computed field initializers, mutable fields and custom destruction. General mutable or resource-owning objects, generated builds, external libraries and arbitrary host code remain open.
- **167–169 · [Liger](losses.py)** exercises unedited Triton functions with literal global constants and default arguments. The checks compare KL divergence with ordinary and log targets, plain and scaled gradients and total variation with an ignored label. Widths 47 and 131 leave five padding elements untouched per row.
- **170–173 · [Transformers](decoders.py)** uses small, seeded two-layer configurations with 426,368–558,848 parameters. The adapter accepts explicitly disabled output flags. Valid positions matched eager MPS on **328/328** token choices per replay with a maximum logit difference below 0.00000072. These checks measure cache and attention behavior with synthetic weights.

## Final build

The checkout and wheel passed [704 tests each](../../evidence/round144/validation.json) and produced identical [400-case reports](../../evidence/round144/compatibility.json) for seed 173033. Both [Qwen generation paths](../../evidence/round144/generate.json) matched the saved sequence of 32 tokens and logits digest. In the [community benchmark](../../evidence/round144/m5.md), FastWan took 93.64 s versus [90.57 s previously](../../evidence/round139/m5.md) and produced the same video SHA-256. A single pair of runs cannot establish a trend. Replay timings include compilation and reference checks and should not be used to compare throughput.

## Reproduce

For an offline audit of the saved results, run `python -m validation.round144.verify` at the repository root. This needs only the Python standard library.

For a live replay, use Apple Silicon with MPS, a CUDA-capable Clang frontend and the [offline Triton compiler](../round121/offline.py). The default worker needs Docker with the pinned Linux image already cached and the pinned Triton 3.5.1 Linux wheel under `.cache/round118/linux`. The recorded run reused offline compiler responses keyed by identical request hashes. Review the [80 pinned files](inputs.json) before running upstream Python. The loader parses build declarations without executing setup scripts.

```sh
python -m pip install 'torch==2.9.1' 'torchvision==0.24.1' 'transformers==4.57.3' '.[compiler,cuda-source]'
python -m validation.round144.fetch
export PYTHONPATH="$PWD" PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1
python -m validation.round144.run outputs/round144/repro
python -m unittest discover -s tests
python benchmarks/compatibility/run.py outputs/round144/repro/compatibility.json --seed 173033
```

For a wheel installed into a separate directory, put that directory first in `PYTHONPATH`, run `python -P -m validation.round144.run outputs/round144/wheel-repro` and check the resolved package location in `runtime.log`. For a seed sweep use the round number multiplied by 1,000 plus 33. Results on a new build will have a different runtime digest.
