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
