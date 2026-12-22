# 1,000 new CUDA kernels on Apple M5 and RTX 4070 Laptop

[Checklist](../../../CHECKLIST.md) · [Results](../../../evidence/field/thousand/summary.json) · [Individual records](../../../evidence/field/thousand) · [Offline verifier](verify.py)

The M5 originally rejected all 1,000 PTX files and all 1,000 cubins before launch. After the compiler changes, **all 1,000 matched the RTX 4070 and the CPU reference in both formats**. A separate set of **168 previously untested kernels passed on the first attempt**. Both M5 builds produced the same pass counts.

## What ran

The sample covers FP32 pointwise functions from 829 repositories in the [pinned KernelBook dataset](https://huggingface.co/datasets/GPUMODE/KernelBook/tree/b76504d85f7f14ef4b1fad81f136f638f2ce625b). It includes indexing, broadcasting, in-place writes, multiple outputs, branching, math and fused arithmetic. All four columns of evidence below reuse the same workloads. Each exact match means the entire output had the same SHA-256 digest as the corresponding CUDA output.

| Interface | Main panel, both references | Byte-identical to CUDA | First attempt on reserved set | Byte-identical on reserved set |
| --- | ---: | ---: | ---: | ---: |
| U17 · PTX | 1,000/1,000 | 555 | 168/168 | 88 |
| U17 · CUDA 12.8 SM89 cubin | 1,000/1,000 | 582 | 168/168 | 91 |
| U03 · generated PyTorch extension | 1,000/1,000 | 490 | 168/168 | 77 |
| U01 · generated CUDA C++ | 1,000/1,000 | 490 | 168/168 | 77 |

**U17** uses the original TorchInductor Triton device functions. Triton compiled each one on the NVIDIA machine with one warp, XBLOCK 32 and PTX 8.5. CuPy on NVIDIA and MetalPort on Apple loaded identical standalone files. The cubin route used only the machine code, with no PTX sidecar or CPU fallback.

**U03 and U01** use [equivalent C++ generated from the same device AST](source.py). For U03, NVCC compiled batches of tensor wrappers registered with PyTorch on CUDA. MetalPort parsed and launched the individual wrappers through its inline extension loader. U01 compared CuPy NVRTC with MetalPort's CUDA C++ frontend. Each generated route was also compared to the original NVIDIA PTX output. These checks cover the tensor and launch interfaces. They do not establish that 1,000 upstream C++ packages install, or that an entire model runs unchanged.

### Selection and numerical checks

- [Selection](select_panel.py) excludes synthetic rows, 300 prior entries and [1,128 prior structural hashes](excluded.json). Names, cache hints and changes to simple numeric constants alone do not earn new cases. A bounded [CPU interpreter](program.py) checks every address, caps allocation sizes and rejects unsupported expressions. No model training or host application code runs.
- The [main lock](lock.json) was fixed before GPU testing. The remaining [168 cases](holdout.json) have distinct normalized bodies from 101 repositories already represented on the main panel. The holdout measures new kernels within this family. It does not test unfamiliar repositories or general CUDA coverage.
- The main sample uses deterministic values in [0.25, 0.875). After an initial square-root domain failure the input interval changed for the entire panel. The kernel list stayed fixed and the NVIDIA tests were rerun. The original selection preflight retains its own interval and seed.
- Each launch checks finite results, read-only inputs, every output and 128 FP32 guard elements on both sides of each allocation. The comparison uses an absolute tolerance of 0.00003 plus 0.00003 times the magnitude of the reference. CPU arithmetic uses NumPy FP64 with FP32 stores. The largest M5-to-CUDA error on the main panel consumed 4.74% of that allowance for PTX, 3.45% for cubins and 69.39% for the generated routes, rounded up.
- The recorded machines were an M5 with PyTorch 2.9.1 and 2.14.0, and an 8 GB RTX 4070 Laptop GPU under WSL2 with PyTorch 2.9.1+cu128, Triton 3.5.1 and CuPy 13.6. Implicit MPS fallback was off. Each M5 launch required a Metal compiler dispatch. These are correctness tests. Timing includes compilation, transfers and comparisons.

### Second input check

A separate seed negates alternating input elements. For 20 kernels the interpreter rejected the signed input before launch, so those used the new seed with positive values. All 1,000 workloads ran again. The generated routes used explicit `--fmad=true`. The NVIDIA results matched a separate run with default compiler options.

**Every GPU pair agreed within tolerance. Both GPUs passed 998/1,000 against FP64 on all four routes.** The two exceptions remain failures of the CPU check. The tolerance and cases are unchanged.

| Zero-based case | What happened |
| --- | --- |
| 281 · GuideFormer | Subtracting nearly equal products scaled by 600 magnified FP32 rounding. The generated Metal C++ route initially exceeded the CUDA allowance by a factor of 2.42. Opting in to fused multiply-add brought the results into exact agreement with CUDA. Both still exceeded the FP64 allowance. |
| 526 · mmaction2 | Four signed values can sum to a small divisor. The weighted sum then amplifies rounding. Both GPUs exceeded the FP64 allowance by a factor of 1.52 at the worst element. |

[Reproduce the rounding check](rounding.py) with `python benchmarks/field/thousand/rounding.py`. An independent NumPy calculation on the pinned inputs reproduces both maximum absolute errors and both worst tolerance ratios for all 12 device, build and route combinations per case. For GuideFormer the two fused operations give −0.44897175 at element 110 versus −0.44903198 with FP64 intermediates. For mmaction2 the small denominator gives −2738.44824 at element 193 versus −2738.57349. The calculation matches 12/12 full output hashes for GuideFormer and 2/12 for mmaction2. It explains the largest discrepancies without implying bitwise equivalence across division implementations.


## What changed

- U17 reads NVPTX pointer metadata, enforces required block dimensions and translates guarded memory operations. It handles additional integer widths, packed registers, bit extraction and address arithmetic. SM89 translation verifies the CUDA 12.8 metadata and cache policy definitions, and handles more predicated schedules and floating-point instructions.
- U03 and U01 preserve access validation when Clang erases an in-place identity store. A genuinely empty kernel still fails. Both accept explicit fused multiply-add for a single-use FP32 product and a compatible sum or difference in the same block. Other uses retain their original rounding.
- General binary linking, arbitrary extensions and unrestricted CUDA C++ remain open. The tests cover a particular compiler and launch profile. They do not cover arbitrary reductions, shared-memory synchronization or third-party runtime dependencies.

## Reproduce

From the repository root, check the saved records using only Python. The verifier checks the locks, duplicate cases, coverage, matched input and program hashes, recorded tolerances, and summary. A fresh numerical comparison requires the GPUs and regenerated files.

```sh
python benchmarks/field/thousand/verify.py
```

Use Python 3.13 with NumPy and PyArrow for selection. Preserve the relative paths when transferring files. The downloaded archive, extracted source, compiled modules and tensor arrays stay in the local cache.

```sh
export PYTHONPATH=.
b=benchmarks/field/thousand
d=.cache/rtx/fresh
python -m benchmarks.field.thousand.select_panel
```

Copy the benchmark directory, `$d/panel.json` and `$d/holdout/panel.json` to the NVIDIA computer. Use the repository root and the same shell variables there. The CUDA build needs NVCC, the PyTorch headers and a matching C++ compiler. Run only from a trusted build cache.

```sh
export TRITON_DISABLE_LINE_INFO=1
python "$b/export.py" 1000
python "$b/compare.py" cuda ptx,cubin cuda
python "$b/compare.py" cuda extension,source ce
METALPORT_HOLDOUT=1 python "$b/export.py" 168
METALPORT_HOLDOUT=1 python "$b/compare.py" cuda ptx,cubin cuda
METALPORT_HOLDOUT=1 python "$b/compare.py" cuda extension,source ce
python "$b/compare.py" cuda ptx,cubin,extension,source fused 0 1000 912304
```

Copy the `exports.jsonl`, `cuda.jsonl`, `ce.jsonl`, `images` and `ref` entries back under both cache directories, plus the main panel's `fused.jsonl`. Run the following in each Mac environment with the compiler dependencies installed. Set `tag=29` for 2.9.1 and `tag=214` for 2.14.0.

```sh
export PYTORCH_ENABLE_MPS_FALLBACK=0
tag=29
python "$b/compare.py" mps ptx,cubin "images$tag"
python "$b/compare.py" mps extension,source "paired$tag"
METALPORT_HOLDOUT=1 python "$b/compare.py" mps ptx,cubin,extension,source "first$tag"
python "$b/compare.py" mps ptx,cubin "stressimages$tag" 0 1000 912304
python "$b/compare.py" mps extension,source "signed$tag-0" 0 500 912304
python "$b/compare.py" mps extension,source "signed$tag-500" 500 1000 912304
```

The signed commands finish writing the records and return a failing status for the two FP64 exceptions. Run them individually and inspect any additional errors. After both builds, `python "$b/verify.py" --collect` validates the paired records and replaces the saved evidence with the new run. The historical pre-fix file stays unchanged.
