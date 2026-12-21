# Three compiler checks on Apple M5

[Plan](../../../COMPATIBILITY_PLAN.md) · [Per-run data](../../../evidence/field/gaps) · [Input revisions and hashes](lock.json)

Each row below ran separately on PyTorch 2.9.1 and 2.14.0 with implicit MPS fallback disabled. Counts are **per build**. Errors are the largest absolute differences across both builds. These are correctness checks. No timings or CUDA equivalence are inferred.

| Task | Input and execution route | Result |
| --- | --- | --- |
| U07.6 | KernelBench FlashAttention example and flash-attention-minimal project, FP32 CUDA via Clang, LLVM and Metal | 8/8 against CPU FP64 SDPA, maximum 5.59e-7 |
| U07.6 | TritonBench FlashAttention, FP16, causal and noncausal, opt-in MPS tensor tiles | 8/8 against CPU FP64 SDPA, maximum 0.001105 |
| U07.6 | TritonBench recurrent attention, 16 heads across two samples, length 1,024 and width 128 | Five valid launches passed against an independent FP64 masked matrix calculation, maximum 7.86e-5. The sixth launch was rejected for an unmasked partial tile |
| U03.5 | MinkowskiEngine FP32 GEMM helper, translated host wrapper and MPS matrix multiplication | 48/48 against its CPU helper built with Apple Accelerate, maximum 9.54e-7 |
| U02.1 | TritonBench matrix transpose and vector addition, Linux Triton 3.5.1 exports on Metal | 31 launches, nine live/frozen transpose comparisons exact including the padding. Both stale launches rejected |

## Attention boundaries

[CUDA and Triton tests](attention.py) call the original KernelBench model and Triton functions. A second CUDA route loads the original two project files and calls their exported forward method. These CUDA examples share a kernel design. Six larger launches used checked per-block device scratch for an extern array. The virtual limit is 32 KiB for one float or i32 array, subject to the global scratch bound. The original minimal project's profiling script also passed on 2.9.1. On 2.14.0 its legacy profiler argument use_cuda raised a TypeError before the forward call. No CUDA timings are emulated.

The original Triton FlashAttention export exceeded compiler resource bounds. The recurrent export failed LLVM validation. Both are compiler rejections. Neither produced a numerical result. With the explicit option `use_compiler(triton_blocks=True)`, rectangular block pointer programs can execute through bounded host control and MPS tensor operations. This route uses multiple GPU operations. It does not produce a single fused Metal kernel. It also passed four upstream matrix-reduction checks. There was no automatic retry or eager SDPA substitution.

[Recurrent test](recurrent.py) observes the original caller without altering inputs or outputs. A 32-row unmasked access at length one is invalid. The benchmark requires that rejection, so importing the entire upstream test script still raises. Partial blocks, overlapping stores and read/write aliases fail before stores are published. No valid numerical case failed. CUDA controls use 1e-5 absolute and relative tolerances. FP16 uses 0.002. Recurrent FP32 uses 1e-4 absolute and 2e-5 relative.

## Extension and specialization boundaries

[BLAS test](blas.py) extracts the two upstream GEMM specializations unchanged. Small, explicit test harnesses provide declarations and tensor entry points. The original GPU helper passes the handle, transpose enums, swapped operands and leading dimensions through the translated host code. The checked replacement implements column-major SGEMM for contiguous FP32 allocations, host scalars and an owned destination. Tests include all transpose pairs, rectangular shapes, beta zero, negative and one, and padded leading dimensions. The CPU reference uses a separate compiled C ABI. No NVIDIA library, native handle or full MinkowskiEngine installation is loaded.

[Specialization test](specialize.py) checks upstream callers, shape constants, dtype, cache reuse after clearing the in-process cache, and changed runtime pitches. A pitch passed as an ordinary scalar can reuse the program. Baked dimensions and element types must match. Exports are selected by the exact request and worker fingerprint.

## Progress on tasks that still need other inputs

- U01.2 and U01.3 passed [Mac checks](../../../tests/test_mac_gaps.py) for nested control flow, active masks after reconvergence, six block widths, rejected mismatched participation, and block-scoped signed, unsigned and FP32 additions. The replacement uses relaxed atomics with device scope. Seven independent counters per launch returned complete ticket sets. CUDA ordering and divergent warp semantics remain unverified.
- U01.5 had no single dominant missing device call in the [original survey](../LOCAL30.md#u03-and-u01). Both builds repeated 96/96 torchsort comparisons. [Triton sine](math_ops.py) now executes libdevice range reduction through local integer tables, multiply-with-carry and software binary64 intermediates. The extra panel includes 13,204 values and an empty input. Maximum finite error was 7.03e-8 against CPU FP64. NVIDIA rounding comparisons remain open.
- U02.5 and U17.5 share [funnel shifts](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#integer-arithmetic-instructions-shf). [Inline Triton](shift.py), textual PTX and CUDA builtins each matched 512 integer results per build, including 31, 32, 33 and UINT_MAX. These checks do not validate binary driver behavior.
- U04.5 supports the [CuPy pointer query](https://github.com/cupy/cupy/blob/main/cupy_backends/cuda/api/runtime.pyx) for an active nonempty Metal allocation. It returns device zero and the opaque owner. CUDA addresses, host pointer queries, CUDA memory type and expired owners are rejected. [Ownership tests](../../../tests/test_cupy_round174.py) include borrowed streams.
- U04.1 remains open. The current upstream files still match the two [pinned problem cases](../../cupy/RESTORED.md). Case 5 fails NVRTC and lacks a defined halo. Case 104 can read before the start of its buffer. Neither was edited or rescored.

## Repeat the checks

Use the [compiler environment](../../compatibility/README.md), including the pinned Docker image and Linux Triton wheel, and Xcode command line tools with Accelerate. Run from the repository root. The first command fetches source only. Inspect the locked projects before running them. Their original Python modules execute tests at import.

```sh
set -e
python -m benchmarks.field.gaps
export PYTHONPATH=.:tests
export PYTORCH_ENABLE_MPS_FALLBACK=0
export METALPORT_TRITON_CACHE="$PWD/.cache/field-triton"
v=$(python -c 'import torch;print(torch.__version__)')
mkdir -p outputs/gaps
for test in attention recurrent blas specialize shift math_ops; do
  python -m "benchmarks.field.gaps.$test" "outputs/gaps/$test-$v.json"
done
python -m benchmarks.field.gaps.verify outputs/gaps "$v"
python -m unittest test_mac_gaps test_cupy_round174 test_visible
```

Run `python -m benchmarks.field.gaps.verify` to check both sets of saved results offline. The [original setup](../LOCAL30.md) covers the separate torchsort control.

## Whole-suite regression

On this revision, discovery with `python -m unittest discover -s tests -v` ran 1,341 tests per environment. PyTorch 2.9.1 passed 1,330 and skipped 11. PyTorch 2.14.0 passed 1,323 and skipped 18. Both had zero failures. Every skipped test ran on the other build. The local environments include the geometry, ONNX and Z3 dependencies. A stale graph test now checks disjoint offset views, preserved neighboring rows and rollback, while still rejecting overlapping views.
