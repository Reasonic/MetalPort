# MetalPort compatibility benchmark

Five independent pass thresholds measure the experimental compiler on an Apple GPU. Each case checks both the execution path and the numerical result. A case counts once, even if it launches several kernels. No score can compensate for a missed threshold in another suite.

| Suite | Scope | Required | Before | Current | Wheel, new inputs |
| --- | --- | ---: | ---: | ---: | ---: |
| U01 | Standalone CUDA device source | 95/100 | 0 | **100** | **100** |
| U02 | Triton pointwise programs | 95/100 | 0 | **100** | **100** |
| U03 | PyTorch inline extensions | 45/50 | 21 | **50** | **50** |
| U04 | CuPy RawKernel projects | 48/50 | 17 | **50** | **50** |
| U07 | Attention configurations | 99/100 | 100 | **100** | **100** |

The M5 passed **400 of 400** cases, up from **138** in the [round 123 snapshot](https://github.com/Reasonic/MetalPort/tree/279b3027766605aafc78158c0b2a73824c14ff66). [Baseline](../../evidence/conformance/before.json), [current](../../evidence/conformance/after.json) and [wheel](../../evidence/conformance/wheel.json) include individual results and failure reasons. The [verification record](../../evidence/conformance/checks.json) covers the build, unit tests and photo application.

**The last failure resolved** was [U01 index 45](https://huggingface.co/datasets/ScalingIntelligence/kernelbench-samples/blob/b32b70bf2d84c7395a94a214e83183152233f298/baseline_eval/level1/deepseek-r1/problem_7/sample_0/kernel.json). The matrix kernel launches 256 threads and exits out-of-range threads before a barrier. The compiler now keeps lanes that returned before any memory access idle at the physical Metal barriers. Active lanes must still agree on the next barrier. [Negative controls](../../tests/test_llvm_backend.py) reject inconsistent active barriers and uninitialized reads without changing caller outputs.

## How the cases were chosen

The [lock file](lock.json) fixes the suite membership, order, hashes and geometry. We selected the cases before the first compiler run, then used their failures during development. These are now regression cases. The second seed changes tensor values while keeping the same code. A separate blind sample would be needed to estimate success on new projects.

- **U01 and U03** use disjoint [KernelBench Level 1 submissions](https://huggingface.co/datasets/ScalingIntelligence/kernelbench-samples/tree/b32b70bf2d84c7395a94a214e83183152233f298/baseline_eval/level1) marked correct in the source dataset. These are model-generated solutions. The pool uses one FP32 global function and supported reference families for matrix operations, activations and selected losses. Selection interleaves problems in hash order and removes duplicate kernel text after stripping whitespace and line comments. U01 has 100 kernels over 32 problems. It compiles each source through the end of its device definition, including preceding declarations. U03 has 50 distinct inline submissions over 26 problems, 38 pointwise and 12 matrix operations. It passes the original C++ and CUDA strings, function list and build options through the MetalPort loader. These are individual extensions, not 50 production packages.
- **U02** uses the permissive [KernelBook snapshot](https://huggingface.co/datasets/GPUMODE/KernelBook/tree/b76504d85f7f14ef4b1fad81f136f638f2ce625b). The sample uses non-synthetic, standalone, one-dimensional pointwise functions with one output, one to ten inputs, static lengths and no external helpers. Hash ordering selected one per repository and excluded repeated bodies after integer normalization. The 100 functions span 36 to 72,000 outputs. Export uses FP32 buffers, XBLOCK 128 and four warps. The CPU reference evaluates a limited AST in NumPy. This suite does not measure arbitrary Triton JIT, matrix or reduction coverage.
- **U04** uses literal RawKernel definitions from 50 distinct public repositories. We searched for CuPy RawKernel calls, inspected short float-buffer examples and selected entries with a reference we could implement independently. The [recipes](raw.py) include simple installation probes, image transforms, sparse operations, reductions and numerical solvers. A pass covers the selected kernel and its arguments. We did not install or run the enclosing application.
- **U07** crosses ten score or mask families with ten length pairs. The cases include dense, causal, local, linear bias, soft cap, document boundaries, prefix, relative bias, indexed buckets and sparse masks. They vary FP32, FP16, BF16, head sharing, query and value dimensions, and fully masked rows. This suite uses dense inputs. Paged caches and rotary updates have [separate tests](../../validation/round123/README.md).

## What counts as a pass

The [runner](run.py) requires MPS, inference mode, explicit fallback disablement, a synchronized Metal result and the expected compiler dispatch counter. A generic PyTorch route alone cannot pass a kernel test. CPU work is confined to preparation, reference calculations, orchestration and validation. Exceptions, unsupported operations, numerical mismatches and missing launches count as failures. Missing fixtures or a changed manifest invalidate a run.

For U01 and U03 both sizes must pass. Matrix widths are 32 and 64, with square dimensions and batch two where applicable. Pointwise inputs have shape 7 × 37 and 7 × 69. The harness supplies the argument layouts used by the calling wrappers, including a pre-transposed right operand where required. U04 checks every tensor after the call, including untouched elements. Default floating-point absolute and relative tolerances are each 0.00003. Each row records maximum absolute error.

U07 uses explicit FP32 attention over the same rounded input tensors. Relative L2 error must be below 0.000005 for FP32, 0.001 for FP16 or 0.008 for BF16. The maximum and log-sum-exp of each row must agree within 0.00002 absolute and relative tolerance. Fully masked outputs must be exactly zero. Each row records relative L2 error.

The before and after runs use seed 1729 and identical harness, manifest and Triton export digests. We corrected the harness to check both attention statistics, pass only declared host scalars and supply the matrix layout required by the wrapper, then reran both versions. The wheel uses seed 70231. No NVIDIA device was used in these measurements. The results measure compatibility, not speed or bitwise CUDA parity.

## Reproduce on Apple silicon

To audit the saved counts, sources and fixture hashes without installing the GPU dependencies, run `python3 validation/conformance/verify.py` from this revision. The [earlier CUDA safety suite](../../validation/round121/kernels.py) also [rejected all eight negative controls](../../evidence/conformance/controls.json) without changing the destination buffers.

Run from the project root with a native Python 3.13 environment, an Apple Clang installation with the CUDA frontend and Docker with Linux amd64 emulation. The Linux container only exports Triton IR. MetalPort runs the workload locally on MPS.

```sh
python -m pip install 'torch==2.9.1' 'numpy==2.2.6' 'pyarrow==24.0.0' 'llvmlite==0.48.0' '.[compiler,cuda-source]'
python benchmarks/compatibility/fetch.py
python -m pip download --only-binary=:all: --no-deps --platform manylinux_2_27_x86_64 --python-version 311 --implementation cp --abi cp311 --dest .cache/conformance 'triton==3.5.1'
docker pull --platform linux/amd64 python@sha256:ef56ae98435cc40d8a27020b0b32a9941515acd5840f0fba34858bb34dd362d1
python benchmarks/compatibility/export.py
PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=0 python benchmarks/compatibility/run.py outputs/conformance/local.json
```

For a single suite append its ID, for example `U04`. For a supplementary run append `--seed 70231`. A full run exits successfully only if all five thresholds pass. Read the case counts even when the exit status is zero.

[Fetch](fetch.py) downloads pinned public files to the ignored project cache and checks SHA-256. The Mac reads Python source as data. The [export worker](export.py) loads just the selected Triton functions in a disposable networkless container without host mounts. Review source and compiler inputs before running. Source availability and redistribution terms belong to the upstream projects. The lock contains identifiers and hashes rather than copies of the upstream files.
