# Running CUDA binaries on Apple Silicon

**All 400 fixed CUDA 12.6 kernels ran on the M5 with or without embedded PTX.** [U17-B passed](SM89_FINAL.md) for both standalone SM89 cubins and machine-code-only fatbins. U17 remains partial pending broader instruction coverage and comparison with a real NVIDIA GPU.

## Try a file

With the optional compiler installed, use the existing CuPy call `cupy.RawModule(path="kernel.fatbin")` or `cupy.RawModule(path="kernel.cubin")`. Request the exact entry symbol with `get_function`. Run a trusted application with

```sh
python -m pip install '.[compiler]'
python -m metalport run --compiler --report report.json your_script.py
```

In the report, `cupy/fatbin_ptx` means the loader extracted embedded PTX. `cupy/sass` means the loader decoded machine instructions. `compiler/llvm_metal` counts Metal launches. No CUDA toolkit, Docker, source file or NVIDIA driver is needed at application runtime.

## Results on Apple M5

[The last six kernels](SM89_FINAL.md) joined the [previous 394](SM89_STORAGE.md). Both builds retained every previous pass on the same files and inputs.

The 0.33 development tree ran on macOS 26.6.2 with [PyTorch 2.9.1](../../evidence/field/sm89-final/binary-2.9.1.json) and [2.14.0](../../evidence/field/sm89-final/binary-2.14.0.json). The table gives counts per build. Implicit MPS CPU fallback was disabled. The [earlier 21-kernel baseline](../../evidence/field/binary.json) records the software, inputs, file hashes, per-entry results and first reason for each rejection.

| Input supplied to CuPy | Passed | Metal launches | Short buffers rejected |
| --- | ---: | ---: | ---: |
| Uncompressed fatbin with PTX | 400/400 | 806 | 927 |
| Default compression with PTX | 400/400 | 806 | 927 |
| All images compressed with PTX | 400/400 | 806 | 927 |
| Standalone SM89 cubin | 400/400 | 806 | 927 |
| Fatbin with only SM89 machine code | 400/400 | 806 | 927 |
| **Total across repeated file layouts** | | **4,030** | **4,635** |

Each round checked four primary kernels and four reserve kernels from the [existing field panel](README.md#cuda-panels). Each kernel appeared in one round, in all five file layouts. Two input variants used seeds 984173 and 984174. Two kernels have extra call signatures. CPU references use the [same numerical rules as the assembly benchmark](PTX.md), including fused color conversion. The largest absolute error was below 0.000003815 in every layout. Every short-buffer check verified the original allocation byte for byte after rejection.

The [runner](binary.py) reads reference PTX to check the fixture identity. Only the binary path reaches the loader. The standalone machine-code passes included indexed copies, fills, scaling, vector multiplication, diagonal writes, exponential functions and double-precision addition and multiplication. The same 400 passed in both machine-code layouts. This study reused fixed operator inputs. It gives no end-to-end model or NVIDIA performance result.

### How we checked that the machine code mattered

Each round also used a separate NVIDIA-assembled store kernel. The 50 synthetic cases varied the argument order, signed or unsigned bound check, immediate value and launch dimensions. Each ran twice, then ran twice more after changing only the immediate field of the MOV instruction. The outputs followed the changed bytes in every case. These **200 launches**, **200 short-buffer checks** and **100 rejected mutations** of the store opcode or argument descriptor are separate from the field totals.

### What happens when a thread processes more than one element?

The original single-stride translator checks the signed bound at entry and on the back edge. The index must advance by the block width or grid width. Branches to an unexpected address, changed limits and unsupported values carried across iterations are rejected.

The earlier [stride tests](binary_stride.py) exercised 30 kernels across 128 seed pairs and threadgroup widths of 1, 7, 17 and 33. Each build passed 30,720 launches and 32,764 short-buffer checks in addition to the table above. See the [2.9.1](../../evidence/field/continuity/stride-2.9.1.json) and [2.14.0](../../evidence/field/continuity/stride-2.14.0.json) results.

### Nested and unrolled loops

This earlier round raised coverage from 183 to 201 kernels. The following breakdown records the gaps before device-function translation.

The [control-flow translator](../../metalport/compiler/sass_cfg.py) follows direct branches, checks where paths rejoin and verifies register types on every path into a block. This includes values carried into the next iteration. When a CUDA binary moves the halves of a pointer separately, MetalPort tracks which halves still match. It rejects dereferences after an unmatched update. A lane exceeding 65,536 total visits to loop headers on this path triggers a rollback. Integer inputs to the new rounded conversion path must fit the exact range checked by the translator.

| Previous first error | Retested | Now run | Still rejected |
| --- | ---: | ---: | ---: |
| Unexpected branch count | 41 | 7 | 34 |
| Invalid loop target | 41 | 11 | 30 |
| **Total** | **82** | **18** | **64** |

All 18 new entries matched the CPU reference exactly on both standard inputs. Of the remaining 64, 31 include internal device functions and use the older control-flow checks. The other 33 encounter unsupported instructions, operands or branch layouts in the new path. These are first errors. The presence of a device function alone does not identify every missing operation.

The [stress runner](sm89_loops.py) adds **200 cases** across ten of the new kernels. The original sparse fixtures have one stored element per row. The additional inputs include empty rows and populated rows with up to 321 entries, crossing 32-lane and four-way unrolling boundaries. Small grids force multiple outer and inner iterations. The stress cases produced 400 Metal launches and 400 short-buffer rejections per build across the two machine-code layouts. Every numerical result matched exactly. See [2.9.1](../../evidence/field/sm89-loops/sm89_loops-2.9.1.json) and [2.14.0](../../evidence/field/sm89-loops/sm89_loops-2.14.0.json).

The [binary tests](../../tests/test_binary.py) also check malformed branches, incompatible registers at joins, mismatched pointer halves and rollback after a store followed by a stuck inner loop. Across 26 related suites, PyTorch 2.9.1 passed 177 tests. PyTorch 2.14.0 passed 176 and skipped one composition test requiring Transformers 4.57.

### Remaining limits

The [fatbin reader](../../metalport/compiler/fatbin.py) accepts bounded CUDA 12.6 containers up to 16 MiB, up to 16 images, with one unambiguous embedded PTX profile or a single machine image. The existing 128 KiB PTX limit applies after decompression. In a mixed container the reader selects PTX and checks the machine image header. It cannot verify semantic equivalence between images.

The [SM89 translator](../../metalport/compiler/sass.py) reads the ELF entry, parameter bank and instructions. It emits checked intermediate assembly for the existing LLVM-to-Metal backend. It accepts a single entry with checked memory accesses. The [device-function translator](SM89_CALLS.md) checks each direct call target and verifies both halves of the return address before resuming the caller. A failed return check rolls back writes. The expanded coverage includes signed byte loads, paired address carries, sign selection, integer-to-float conversion, FP32 fused multiply-add, min/max, unsigned mask comparisons and clipping predicates. It handles selected 32-bit word operations, paired registers, floating-point products and double arithmetic. A raw word carries no source type. Pass the correct scalar widths and buffer layouts. A Python float in a 32-bit machine-code slot is packed as FP32.

The [latest tests](SM89_FINAL.md) cover constant addressing, shared-memory compare-and-swap and indirect pointers. The [large timestep stress case](SM89_FINAL.md#timestep-precision) still differs from high-level PyTorch. General control flow, linking, arbitrary instructions, other GPU architectures, driver handles and device-side fault parity remain open. The M5 test used CPU references. No NVIDIA GPU ran these files.

## Regression checks

The following wheel and stride results describe earlier builds. See the [latest source and wheel runs](SM89_FINAL.md#reproduce) for the current results.

**Follow-up** · The [next compatibility build](PORTFOLIO.md) resolved the four PyTorch 2.14 failures below. The original results are retained for comparison.

The [five binary tests](../../tests/test_binary.py) passed on both PyTorch builds. On 2.9.1 the source and installed wheel each passed 872 tests and skipped one native stream test. On 2.14.0 the wheel passed that stream test, with 833 total passes, 36 skips and four failures. All four failures also reproduced on the unchanged starting commit `4011cff` under 2.14.0.

| Existing 2.14.0 failure | Check |
| --- | --- |
| `test_attention_grad.AttentionGrad.test_piecewise_score_cancellation` | Bias gradient at a score boundary |
| `test_attention_routes.AttentionRoutes.test_unmasked_dense` | Dense attention output |
| `test_fp8_storage.Storage.test_mps` | FP8 storage |
| `test_tiles.BlockFP8.test_codes_and_ties` | FP8 encoding and ties |

## Reproduce the test

First generate the two PTX directories and manifests using [the PTX instructions](PTX.md#reproduce). The following fixture build uses Linux x86-64 CUDA 12.6.85 `ptxas` and `fatbinary` from the CUDA 12.6.3 redistributable. Place those two executables under `.cache/binary/tools`. The tested `cuda_nvcc-linux-x86_64-12.6.85-archive.tar.xz` SHA-256 was `840deff234d9bef20d6856439c49881cb4f29423b214f9ecd2fa59b7ac323817`.

```sh
docker run --rm --platform linux/amd64 --network none \
  -v "$PWD/.cache/binary:/work" -v "$PWD/.cache/ptx:/inputs:ro" \
  -v "$PWD/benchmarks/field:/bench:ro" -w /work \
  python@sha256:ef56ae98435cc40d8a27020b0b32a9941515acd5840f0fba34858bb34dd362d1 \
  sh -ec 'export PATH=/work/tools:$PATH; python /bench/build_fatbins.py /inputs'
export PYTORCH_ENABLE_MPS_FALLBACK=0
mkdir -p outputs/binary
python -m benchmarks.field.binary outputs/binary/local.json --seed 984173
python -m benchmarks.field.binary_order outputs/binary/order.json --seed 984173 --repeat 4096 --machine
python -m benchmarks.field.verify_binary outputs/binary/local.json --root .cache/binary --atomic-order outputs/binary/order.json
python -m benchmarks.field.sm89_loops outputs/binary/loops.json --seed 812143
python -m benchmarks.field.binary_stride outputs/binary/stride.json --repeat 128 --seed 16728300
```

For an offline audit of the [latest reports](../../evidence/field/sm89-final/), run `python -m benchmarks.field.verify_sm89_final`. See [device-function and boundary tests](SM89_FINAL.md#reproduce) to repeat the additional probes. This checks batch membership, reference names, hash syntax, launch counts and paired results. With `--root` it also rehashes the local files. Neither audit repeats GPU execution.

## Atomic addition and the strict audit

The strict `verify_binary` command compares the entire result record across PTX layouts and separately across machine-code layouts. The current `--machine` control repeats primary 150 in all five layouts. A change to the error maximum in machine code requires a matching control for those layouts as well. In the earlier 72-kernel checkout it passed on 2.9.1 and flagged **primary 150** on 2.14.0. In the installed wheel it flagged that same kernel on both builds. The backward upsampling kernel uses `atom.global.add.f32`. All numerical comparisons passed at the original CPU limits of `rtol=atol=3e-5`, but the maximum absolute errors differed between layouts.

[Repeating the prepared kernels](binary_order.py) showed that even the same input and layout can produce either 0.0000002384185791015625 or 0.000000476837158203125. Four inputs, three layouts and 256 repeats produced 3,072 observations per build. Both maxima occurred in each layout on [2.9.1](../../evidence/field/continuity/atomic-order-2.9.1.json) and [2.14.0](../../evidence/field/continuity/atomic-order-2.14.0.json). This is consistent with different accumulation orders.

`verify_continuity` supplies that independent control to `verify_binary.verify`. Only primary 150 can differ, only in `max_abs`, and the corresponding repeated layout must have produced that value and demonstrated variation. All other fields must agree. The standalone CLI retains its strict equality check by default.

The [2.9.1 wheel](../../evidence/field/continuity/wheel-sm89-2.9.1.json) and [2.14.0 wheel](../../evidence/field/continuity/wheel-sm89-2.14.0.json) reproduced that earlier 72-kernel result. With the compiler extra installed, the wheel ran another 6,144 atomic probes across both builds. To compare a new report with its own control, use the same runtime, seed and fixtures. The optional CLI flag checks the fixture hashes. It rejects a control with a different runtime.

```sh
python -m benchmarks.field.binary_order "$out/order.json" --repeat 256 --seed 984173
python -m benchmarks.field.verify_binary "$out/binary.json" --root .cache/binary --atomic-order "$out/order.json"
python -m benchmarks.field.verify_continuity
```
