# Five rounds of CUDA extension transfer on M5

Each round checks the five compiler suites with a different seed. A full score measures the fixed cases and does not imply unrestricted support. Inputs are pinned by [SHA-256](inputs.json). The upstream files stay outside this repository. Tests use a 10-core Apple M5 with 32 GB of memory and implicit MPS fallback disabled. Warm timings in milliseconds include synchronization.

### Published build compared with this checkout

The [wheel built locally from published commit 76ccca6](../../evidence/round139/before.json) completed **1 of 8 validation scripts** in dynamic placement. The final checkout and wheel each completed **8 of 8** in both modes. The decoder comparisons already passed on the baseline wheel. The seven failures include two scripts exercising the same CuPy integration. A script can check several functions or include an expected rejection. The numbers describe this development set and cannot predict the pass rate for arbitrary repositories.

| Check | Previously | Current result |
| --- | --- | --- |
| Activation extensions | Missing module | Three forwards and gradients |
| Vision-RWKV | Preprocessor rejection | Shared implementation passes, newer forward rejected |
| TorchSparse | Missing CPU method | Five direct CUDA exports |
| M2M-VFI splat and model | Compiler options rejected | Operator and full model pass |
| torch-ngp | Build flags rejected | Frequency encoder and input gradient pass |
| Liger backward | Overlapping access in a narrow tile | All three backward kernels pass |
| Decoder attention | Already passed | All three models still pass |

## 139 · Single-file extension packages

The baseline wheel failed at the original module's import of `swish_cpp`. The compiler now accepts qualified CUDAExtension constructors and a single CUDA translation unit containing pybind bindings. Host helpers can carry CUDA host/device attributes. The checked ABI covers device comparisons, error checks and half-precision math used by the headers.

[Swish, hard swish and Mish](activations.py) from CoinCheung's pytorch-loss ran on 37, 2,039 and 65,539 values. Tests compare forward and backward exports against PyTorch CPU autograd in both placements. The original SwishV3 and MishV3 classes drive their forwards. The hard swish test calls the original binding. Each time is the median of three warm forwards. [Results](../../evidence/round139/139.json)

## 140 · Vision-RWKV and large launch signatures

The original OpenGVLab shared-memory kernel failed on arithmetic macros. A second implementation had too many Metal arguments. The compiler now accepts bounded parenthesized expressions and packs scalar arguments and lengths into one metadata buffer when separate bindings would exceed the Metal limit. Output coverage and bounds checks remain active. Negative tests verify rollback on a short final output and rejection of an oversized signature.

[Vision-RWKV](vision.py) runs unmodified FP32 C++ and CUDA units, with the launch inputs supplied by the harness. At 32, 64 and 128 tokens the shared-memory forward agreed with a dense expansion of the upstream recurrence within 0.0000003. All four backward outputs agreed with the published formulas within 0.00008. The new variant's backward also ran. Its forward uses divergent full-mask shuffles and remains rejected. These are operator checks.

The original recurrence subtracts a shifted diagonal and inserts the preceding key without decay at each step within a segment. The published key and value gradient formulas differ from autograd on that forward by up to 0.02714 in these cases. The [results](../../evidence/round139/140.json) separate that discrepancy from translation error. They do not validate training or CUDA parity.

## 141 · Mixed registration and sparse point clouds

[TorchSparse](sparse.py) combines hash table classes and tensor operators in the same registration unit. Previously the namespace import led to a missing CPU method. A constrained setup reader now discovers device-selected source lists without executing setup. Direct pybind exports resolve to unique CUDA providers on demand. Scoped device dispatch selects those imported methods for MPS tensors. No class registration code runs.

At 17, 257 and 1,025 points the original count, voxelization and interpolation wrappers and two backward exports matched CPU scatter, gather and autograd. Negative indices and empty voxels are included. [Results](../../evidence/round139/141.json) cover 18 launches per mode in the pinned source subset. Unsupported half atomics reject independently of float. The full package initialization, hash tables, sparse convolutions and training are outside this test.

## 142 · M2M-VFI end to end

The baseline rejected legacy CuPy compilation options. The compiler now accepts inert SDK search hints on self-contained sources only, keeps tensor owners through inline named-tuple stream wrappers and accepts a null argument only for an LLVM-proven unused pointer. No user include paths reach Clang.

[Soft splatting](splat.py) checks sum, average, linear and soft weighting plus both sum derivatives against CPU scatter and autograd. [Full M2M-PWC](interpolate.py) runs the original 7,610,715-parameter model with seeded weights on two 113 × 125 frames. A second pass with identical weights replaces only the cost volume and splat functions with CPU references. The two outputs at 25% and 50% differ by at most 0.0000061 across both placements. [Results](../../evidence/round139/142.json) cover 26 Metal launches for the full model per mode. No checkpoint quality or speed comparison is implied.

## 143 · JIT encoders, narrow Triton tiles and cached decoding

The [torch-ngp encoder](frequency.py) loads from the original Python module and JIT build declaration. The previous wheel rejected the build flags. The new path accepts a restricted C++14 subset, CUDA half exclusion resets, unsigned constants, scale-by-power-of-two and sine operations. The compiler keeps precise math when presented with the fast math hint. For degrees 3, 6 and 8, the largest FP32 error against CPU sine and cosine was 0.0000045. The largest absolute gradient difference was 0.00150 at degree 8, where frequency multipliers reach 128. This tests the frequency encoder only.

[Liger](gates.py) overwrites two input buffers with gradients. With four default warps and a 32-column tile, duplicate reads tripped the in-place ownership check. The JIT picks one warp for 32 columns or two for 64 in recognized single-range in-place kernels when no warp count is specified. Explicit warp counts and the overlap guard stay in force. SwiGLU, tiled SwiGLU and tanh GeGLU backward matched CPU autograd in six cases with the padding intact.

[OLMo 2, Granite and Phi-3](decoders.py) each use two small randomly initialized layers from Transformers. The test compares FlexAttention to eager MPS with left padding, 37-token prefill and two cached calls of five and one token. Each placement matched 246 of 246 valid top choices, including the sliding-window case. [Results](../../evidence/round139/143.json)

## What the results cover

The model sources were new to these checks. Liger's forward kernels were tested earlier. These cases informed implementation and now serve as regression tests. Five seeds exercise the same 400 cases. A passing case requires the specified numerical checks with implicit fallback disabled. The CPU implementations here supply comparison values. Backward exports run under inference mode and do not establish general training support.

**U03 is still partial.** Direct tensor functions can run alongside unsupported classes in a mixed module. The classes themselves have no translated object lifetime or method dispatch. The current loader also cannot run arbitrary generators, link external CUDA libraries or implement every C++ host API. Vision-RWKV's newer forward additionally needs device semantics beyond the present shuffle implementation.

## Reproduce

Use Apple silicon with Clang and an [external Triton worker](../round121/README.md) running Triton 3.5.1. Review upstream Python before running it. The fetcher checks the [43 pinned files](inputs.json). No third-party setup script is run.

```sh
python -m pip install 'torch==2.9.1' 'torchvision==0.24.1' 'transformers==4.57.3' '.[compiler,cuda-source]'
python -m validation.round139.fetch
export PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1
for mode in source dynamic; do
  for test in activations vision sparse splat interpolate frequency decoders; do
    python -m validation.round139.$test "$mode"
  done
  python -m validation.round139.gates "$mode" /path/to/triton-worker
done
python -m unittest discover -s tests
python benchmarks/compatibility/run.py compatibility.json --seed 143033
python -m validation.round139.verify
```

The last command checks the saved [source and wheel replays](../../evidence/round139/replay.json), [compiler suite](../../evidence/round139/compatibility.json), [unit tests](../../evidence/round139/validation.json), [Qwen generation](../../evidence/round139/generate.json) and [M5 benchmark](../../evidence/round139/m5.md) offline.
