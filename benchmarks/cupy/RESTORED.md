# CuPy on Apple M5 with caller inputs restored

[Checklist](../../CHECKLIST.md#seven-partial-items) · [Previous run](../frontier/NEXT.md) · [Corpus selection](README.md) · [M5 benchmark](../../evidence/restore/m5.md)

**199 of 200 kernels built on Metal.** The remaining solver contains incomplete CUDA. We also ran a separate experiment with two explicit source repairs. That version built all 200 and passed both numerical probes for each repaired kernel. U04-B remains open for unedited sources.

## What changed

We kept the [same 200 entries](kernels.json) from 161 repositories. The first two rows compare the [previous compiler](https://github.com/Reasonic/MetalPort/commit/90259a3aad44902ddafaa9da51bf12a36e30ccc1) and this build on identical inputs. Each successful build requires Clang, LLVM lowering and an MPS shader pipeline. No implicit CPU fallback was enabled.

| Input | Previous compiler | This build | Gain |
| --- | ---: | ---: | ---: |
| Extracted CUDA literals only | [163/200](../../evidence/nextB/kernels.json) | [192/200](../../evidence/restore/kernels.json) | +29 |
| Same seven caller profiles on both compilers | [164/200](../../evidence/restore/before-callers.json) | [199/200](../../evidence/restore/restored.json) | +35 |
| Experimental source edits to 5 and 104 | — | [200/200](../../evidence/restore/repaired.json) | Separate test |

All previously passing entries still build. Caller inputs alone fixed entry 183 on the previous compiler. The other six required compiler work as well. These cases guided development, so the results measure regression coverage. They cannot predict a success rate for unseen models.

## Numerical checks

The [additional probes](../../evidence/restore/caller.json) cover the 37 previous failures. Each runs two input variants on Metal and compares against an independent CPU calculation. The checkout and [installed wheel](../../evidence/restore/wheel-caller.json) produced identical reports.

| Scope | Outcome |
| --- | --- |
| 35 previously rejected kernels with original logic | 70/70 output checks passed |
| Original case 104 | 2/2 launches rejected on bounds checks. Both preserved the original buffers |
| Original case 5 | No launch possible |
| Source repairs to cases 5 and 104 | 4/4 output checks passed |
| [Original numerical suite](../../evidence/restore/numerical.json) | 42/42 passed |
| Classifiers with seeded weights | 20/20 in [source placement](../../evidence/restore/models-source.json) and 20/20 in [dynamic placement](../../evidence/restore/models-dynamic.json) |

The probe file records 74 successful launches and two expected rejections. Its runner fails if either rejection disappears or a different test fails. FP32 checks use absolute and relative tolerances of 0.00003. The binary64 buffer fixtures compare exact words. Small, controlled inputs exercise specific paths. For example, case 11 checks basis construction, while case 163 checks discarded search slots and block reductions. The latter does not validate a full search. The tests do not establish numerical parity for all 200 entries or validate NVIDIA hardware behavior.

## Checklist for the 37 previous failures

IDs use the zero-based [locked manifest](kernels.json). A check means both controlled executions passed with original kernel logic.

| Checked | Kernel group | IDs |
| --- | --- | --- |
| ✓ | Caller-generated tables, types and options | 13, 33, 60, 72, 98, 168, 183 |
| ✓ | Pointer tables and mixed packet metadata | 0, 2, 6, 20, 136, 166, 180 |
| ✓ | Binary64 buffers | 7, 30, 64, 172, 187 |
| ✓ | Wider launches and shared memory | 11, 18, 163 |
| ✓ | Image warps and projection | 56, 125, 177 |
| ✓ | Ordered dynamic programming and ray marching | 50, 154, 179 |
| ✓ | Hash insertion, maximum reduction and partition updates | 70, 152, 188 |
| ✓ | Ring variance, complex fields and phase rotation | 73, 84, 141 |
| ✓ | Random walk | 105 |
| Open | Solver cannot compile as supplied | 5 |
| Open | Rotated boxes fail bounds checks | 104 |

## Why two cases need edits

- **[5 · 14-moment solver](https://github.com/aladinibz/AladinEquationVinfinity/blob/09fa820d677b098821d27dc325318592b2350ecd/Sims/ct_entropy_solver_14momentKurtisis.py)** has variadic device stubs, undefined asynchronous copy helpers and scalar stores into `float4`. It also reads halo cells that no lane initializes. The pinned file supplies no caller that resolves these choices. The [experiment](recovery.py) removes unused stubs, reads density and neighboring pressure from snapshots, and writes the three heat-flux components while preserving the fourth. It keeps the supplied constraint equations. This is one interpretation of the incomplete stencil. It changes the interface and cannot establish equivalence to the intended solver.
- **[104 · rotated intersection over union](https://github.com/NVIDIA-TAO/tao-deploy/blob/afaddd09e8182c9f6964da12a60976a855d6fb0e/nvidia_tao_deploy/cv/pointpillars/utils/rotate_iou_pycuda.py)** compiles. Its insertion sort compares `vs[i - 1]` when `i` starts at zero. MetalPort rejects that read and discards the writes. Starting the loop at one passes the two box-overlap controls.

[NVIDIA NVRTC 12.6.77](../../evidence/restore/nvrtc.json) independently rejected the original case 5 for all three targets, compute 7.5, 8.9 and 9.0. It reported three undefined async copy operations and three invalid assignments. Both edited kernels and the original case 104 produced PTX on all three targets. These are offline compilation results. No NVIDIA GPU execution was performed.

Both edits are confined to [the experimental benchmark](recovery.py). MetalPort does not patch applications by kernel name.

## Caller profiles

[The profile builder](callers.py) supplies caller-selected data and flags in a separate run. It reads pinned files as text. The report records the resulting source digest and options. The same host program can instantiate other types and shapes.

| IDs | Supplied input |
| --- | --- |
| 13, 168 | Ranked combinatorial mask tables for 16 positions, with a second five-position table for 13 |
| 33 | FP32 reader and writer helpers, batch 4 and C++14 |
| 60 | FP32 type and norm multiplier |
| 72 | Hash-checked predicate header inlined once with its include guard removed, C++17 and no host search paths |
| 98 | FP32 distance calculation with two batches, five features and 17 by 9 points |
| 183 | Five time bins via `-DT_BINS=5` |

These are explicit launch profiles. A raw string alone cannot supply missing tensors, template choices or build options.

## Compiler scope and limits

- **Pointer tables** accept a tuple of resident buffers with checked offsets, type tags and lengths. Mixed metadata tables can include literal integers. MetalPort never follows a numeric CUDA address. Overlapping writable storage, invalid entries and oversized arenas fail. See [table examples](table_checks.py).
- **Memory and synchronization** now cover additional multidimensional shared arrays, constant offsets, split-word reductions and a packed argument path for large signatures. Sentinel-based 64-bit insertions accept keys from 0 through 4,294,967,294. Polling and mixed atomic kernels can use a bounded serial grid on Metal. Grid order matters for case 154. This path prioritizes correctness on the selected fixtures and has no throughput guarantee.
- **Numbers and sampling** include finite binary64 arithmetic with integer operations and `int64` bit views, compensated phase evaluation, complex FP32 pairs and explicit linear texture descriptors. Unsupported ranges and storage conversions can reject a launch. Native MPS FP64 tensors and arbitrary CUDA texture handles remain unsupported. See [binary64 checks](double_checks.py) and [texture probes](image_checks.py).
- **Random walks** use XORWOW with the seed mapping checked against NVIDIA cuRAND 10.3.9.90. Only zero subsequence and offset are supported. [CPU walk checks](extended_checks.py) use two seeds. No NVIDIA library is shipped or required to run them.

## Reproduce on Apple silicon

Follow the [environment setup](../frontier/README.md#reproduce-on-apple-silicon) first. Run from the repository root. The fetch step downloads checksum-pinned third-party sources. Review the inputs before executing the probes. The [classifier instructions](README.md) cover the separate model downloads.

```sh
export PYTHONPATH="$PWD" PYTORCH_ENABLE_MPS_FALLBACK=0
out=outputs/local
python -m benchmarks.cupy.run --fetch --callers "$out/restored.json"
python -m benchmarks.cupy.run "$out/kernels.json"
python -m benchmarks.cupy.numerical "$out/numerical.json"
python -m benchmarks.cupy.caller_checks "$out/caller.json"
python -m benchmarks.cupy.run --repairs "$out/repaired.json"
```

The [optional NVIDIA compile control](nvrtc_recovery.py) uses Docker with networking disabled, the Python image pinned in [round 123](../../validation/round123/nvrtc.py) and the Linux x86-64 NVRTC 12.6.77 wheel in `.cache/nvrtc-wheels`. With both cached, run `python3 -m benchmarks.cupy.nvrtc_recovery "$out/nvrtc.json"`.

Run `python3 -m benchmarks.frontier.verify --restored` to audit the committed reports offline. The audit also checks the other six B milestones, [unit-test records](../../evidence/restore/validation.json), [400 compatibility cases](../../evidence/restore/compatibility.json), [Qwen token and logits checks](../../evidence/restore/generate.json) and the FastWan video hash.
