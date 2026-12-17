# Five rounds of CUDA extension transfer on M5

Each round checks the five compiler suites with a different seed. A full score measures the fixed cases and does not imply unrestricted support. Inputs are pinned by [SHA-256](inputs.json). The upstream files stay outside this repository. Tests use a 10-core Apple M5 with 32 GB of memory and implicit MPS fallback disabled. Warm timings in milliseconds include synchronization.

## 139 · Single-file extension packages

The published wheel failed at the original module's import of `swish_cpp`. The compiler now accepts qualified CUDAExtension constructors and a single CUDA translation unit containing pybind bindings. Host helpers can carry CUDA host/device attributes. The checked ABI covers device comparisons, error checks and half-precision math used by the headers.

[Swish, hard swish and Mish](activations.py) from CoinCheung's pytorch-loss ran on 37, 2,039 and 65,539 values. Tests compare forward and backward exports against PyTorch CPU autograd in both placements. The original SwishV3 and MishV3 classes drive their forwards. The hard swish test calls the original binding. Each time is the median of three warm forwards. [Results](../../evidence/round139/139.json)
