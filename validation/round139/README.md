# Five rounds of CUDA extension transfer on M5

Each round checks the five compiler suites with a different seed. A full score measures the fixed cases and does not imply unrestricted support. Inputs are pinned by [SHA-256](inputs.json). The upstream files stay outside this repository. Tests use a 10-core Apple M5 with 32 GB of memory and implicit MPS fallback disabled. Warm timings in milliseconds include synchronization.

## 139 · Single-file extension packages

The published wheel failed at the original module's import of `swish_cpp`. The compiler now accepts qualified CUDAExtension constructors and a single CUDA translation unit containing pybind bindings. Host helpers can carry CUDA host/device attributes. The checked ABI covers device comparisons, error checks and half-precision math used by the headers.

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
