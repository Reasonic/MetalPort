# U17 on Apple M5 · 394 of 400 machine-code kernels

> This report describes the 394-kernel build. [The follow-up](SM89_FINAL.md) covers the remaining six kernels and the full 400-kernel replay.

MetalPort ran **394/400 kernels (98.5%)** from standalone CUDA 12.6 SM89 cubins and the same 394 from machine-code-only fatbins. The [previous build](SM89_HELPERS.md) passed 303. All 303 still passed. The [three layouts with embedded PTX](BINARY.md#results-on-apple-m5) each passed 400/400.

These are fixed operator tests on macOS 26.6.2 with PyTorch 2.9.1 and 2.14.0. Both builds ran on the same M5 with implicit MPS fallback disabled. Each test uses the original file hash, entry point and CPU reference. The results measure coverage on this panel. They cannot predict an unseen model's success rate, demonstrate end-to-end application support or establish parity with NVIDIA hardware.

## Where the gains came from

| Previous result | Files | Now execute | Still rejected |
| --- | ---: | ---: | ---: |
| Passed | 303 | 303 | 0 |
| Failed to load | 36 | 33 | 3 |
| Loaded but failed translation | 61 | 58 | 3 |
| **Total** | **400** | **394** | **6** |

All 400 now load. The primary panel passed 195/200 and the reserve panel passed 199/200. The 91 additions span 12 repositories, including Caffe, FasterTransformer, CNTK, Darknet, Kaldi, ONNX Runtime and TensorRT. The TensorRT cases are individual CUDA kernels. Serialized TensorRT engines remain unsupported.

- The [loader](../../metalport/compiler/sass.py) checks constant banks, shared storage, initialized data and a limited set of symbol relocations. It recognizes the checked CUDA assertion sequence and verifies its target and continuation before replacing it with a trap.
- The [control-flow translator](../../metalport/compiler/sass_cfg.py) tracks address halves, carry bits and predicate-dependent register definitions. It can check the validity of a conditional scalar at runtime and abort before committing invalid writes. It still rejects unresolved pointer provenance.
- [Scheduling](../../metalport/compiler/sass_calls.py) keeps paired address instructions together across independent work and validated join declarations. [Integer reductions](../../metalport/compiler/sass_reduction.py) can distribute a warp sum across lanes when the atomic result is discarded and the intermediate state stays unobservable.
- The compiler handles additional shifts, uniform arithmetic, signed address displacements, vector stores and selected double operations. The [directed multiplication test](../../tests/test_sass_storage.py) checked 256 finite products bit for bit against exact rational arithmetic with upward rounding, including signed zero.
- Large store-heavy shaders can share one bounds and ownership check. This addressed a cold Metal compilation stall on a border-copy kernel. We did not measure a steady-state speedup.

## What ran

All counts below are **per PyTorch build**. Repeated layouts, variations and diagnostic launches do not increase the count of covered kernels.

| Check | Result |
| --- | ---: |
| [Fixed panel](BINARY.md#results-on-apple-m5) across five layouts | 4,006 launches and 4,611 short-buffer checks |
| New kernels matching the CPU exactly on standard inputs | 72/91 |
| Largest absolute error among the 91 on standard inputs | 0.000001908 or less |
| [Replay of the additions](sm89_storage.py) across both machine layouts | 71,426 launches and 83,534 short-buffer checks |
| Largest absolute error in the replay | 0.000019074 or less |
| [Additional voxel feature cases](sm89_voxels.py) | 68 exact launches and 272 short-buffer checks |
| [Targeted device calls](sm89_storage_edges.py) | 24 unmodified launches and 24 short-buffer checks |
| Malformed image or call variants rejected | 110/110 |
| Invalid launches with rollback checked | 8/8 |
| Prior sparse loop stress cases repeated | 200/200 |
| Separate atomic-add observations for primary 150 | 81,920 |

The replay used 192 consecutive pairs of seeds starting at 725110. Primary 109 had no observable writes in pair 187, counting from zero. Both masked inputs stayed in the replay. We added one launch from seed 984173 in each layout to exercise the short-buffer guard. This accounts for two launches in the total. The largest deviation came from primary 176, a variance gradient. It stayed below 0.00003.

The voxel feature checks used widths of four and five and 17 capacities from 1 through 65. Each launch included an empty batch and a count above capacity. One active cell per populated batch kept atomic reservation order deterministic. The tests checked feature values, coordinates, point counts, counters and untouched padding. They do not establish ordering under contention.

The malformed variants covered shared storage size and ownership, overlapping literal data, unknown relocations, assertion targets and return addresses. The rollback probes shortened dynamic shared storage, changed the Y and Z block dimensions and let a second thread attempt to read an uninitialized local scalar. Each test checked that original buffers were unchanged.

## Packaged wheel and fresh inputs

The extracted 0.33.0 development wheel ran the full five-layout panel again with seeds 873512 and 873513. It accepted the same 394 machine-code entries and all 400 embedded PTX entries on each build, with **4,006 launches and 4,626 short-buffer checks** per build. These are fresh inputs for the same kernels. The source and wheel share the same runtime source hash.

The strict comparison flagged different maximum errors for primary 150 across the PTX layouts. The two values were approximately 0.000000238 and 0.000000477. The wheel control repeated the four inputs 4,096 times per layout on 2.14.0 and 6,144 times on 2.9.1 (pooled counts from 4,096 and 2,048 repetitions). All three PTX layouts reproduced both values. Both machine layouts agreed in the panel.

**One supplemental control remains inconclusive.** On 2.9.1 the standalone cubin showed the same maximum on all 6,144 repetitions of the varying input. The optional five-layout variability check requires variation in every layout and fails for that wheel. The wheel audit uses the existing PTX-only variability check, requires strict matching between the two machine layouts and checks both machine histograms for the reported maxima. The main source results passed the unmodified five-layout control on both builds. Each control uses the corresponding software, input seed and file hashes.

The source checkout and the extracted wheel each ran 204 compiler and integration tests. PyTorch 2.9.1 passed all 204. PyTorch 2.14.0 passed 203 and skipped one composition test that requires Transformers 4.57.

## Device functions and actual call coverage

The loader now sees **78 images with internal functions**, up from 71. The same 71 still passed and four more passed, bringing the total to **75/78**. Across all 400 images the inventory contains 108 internal bodies and 259 direct calls. Those counts include three rejected images.

Ordinary inputs reached **0/8** newly probed return sites. Targeted inputs reached **8/8** in each machine layout. The [probe](sm89_paths.py) changes one expected return address to an impossible odd address. The unmodified image must first pass its numerical test. A device assertion on the instrumented image witnesses the selected return.

| Kernel | Targeted input | Sites reached |
| --- | --- | ---: |
| Primary 109 · indexed scatter | Large 64-bit divisors with only the first row live | 2/2 |
| Primary 118 · average pooling gradient | Zero, very small and very large gradients | 1/1 |
| Reserve 189 · bias update | Extreme scale, threshold and ratio combinations | 4/4 |
| Reserve 197 · tanh | A zero numerator in the double division path | 1/1 |

The pooling test with a subnormal result differed from the CPU by about 2.94 × 10⁻³⁹. The other targeted launches matched exactly. The earlier [nine observed returns out of 129](SM89_HELPERS.md#what-actually-ran) belong to a separate group. The eight new observations do not imply full path coverage.

## Six kernels still rejected

| Panel ID | Kernel | Remaining work |
| --- | --- | --- |
| Primary 55 | llama.cpp · `timestep_embedding_f32` | Resolve the indirect constant address and validate local storage. |
| Primary 65 and 159 | TensorRT · `generateFeatures_kernel_4x` and `generateFeatures_kernel` | Implement `ATOMS.CAST.SPIN` and verify synchronization under contention. |
| Primary 162 | Caffe · `LRNFillScale<float>` | Prove that split address calculations remain valid across divergent blocks. |
| Primary 165 | CNTK · `_addMaxPoolingGradientLoopOut<float>` | Track the carry from a discarded low word and a later recomputed pointer half. |
| Reserve 63 | CNTK · `_assignRowStackValuesOf<float>` | Resolve indirect buffer addresses while preserving allocation identity. |

U17-B stays open until all 400 run in both layouts. U17-C still needs NVIDIA driver, numerical and fault comparisons. The loader targets a bounded single-entry SM89 subset. General linking and other NVIDIA architectures remain outside this result.

## Reproduce

Build the fixtures using the [CUDA 12.6 instructions](BINARY.md#reproduce-the-test). From the repository root, run each command in a fresh process in each PyTorch environment. Use a separate output directory for each build.

```sh
export PYTORCH_ENABLE_MPS_FALLBACK=0
v=$(python -c 'import torch; print(torch.__version__)')
out=outputs/sm89-storage
mkdir -p "$out"
python -m benchmarks.field.sm89_loops "$out/sm89_loops-$v.json" --seed 812143
python -m benchmarks.field.binary "$out/binary-$v.json" --seed 984173
python -m benchmarks.field.binary_order "$out/binary_order-$v.json" --seed 984173 --machine --repeat 4096
python -m benchmarks.field.sm89_storage "$out/sm89_storage-$v.json"
python -m benchmarks.field.sm89_storage_edges "$out/sm89_storage_edges-$v.json"
python -m benchmarks.field.sm89_voxels "$out/sm89_voxels-$v.json"
python -m benchmarks.field.verify_binary "$out/binary-$v.json" --root .cache/binary --atomic-order "$out/binary_order-$v.json"
```

For the wheel pass, install the wheel in a separate environment. Keep the checkout on the import path for the benchmark package only, with the installed wheel first. For example, after the main run, use the following commands from the checkout in each build environment.

```sh
python -m pip wheel --no-deps --no-build-isolation -w "$out/dist" .
python -m pip install --no-deps --target "$out/package-$v" "$out"/dist/metalport-*.whl
export PYTHONPATH="$PWD/$out/package-$v:$PWD"
python -P -c 'import metalport; print(metalport.__file__)'
python -P -m benchmarks.field.binary "$out/wheel_binary-$v.json" --seed 873512
python -P -m benchmarks.field.binary_order "$out/wheel_order-$v.json" --seed 873512 --machine --repeat 4096
# Optional stricter check. This requires variability in all five layouts.
python -P -m benchmarks.field.verify_binary "$out/wheel_binary-$v.json" --root .cache/binary --atomic-order "$out/wheel_order-$v.json"
```

To audit the [checked-in reports](../../evidence/field/sm89-storage/) without launching a GPU, run `python -m benchmarks.field.verify_sm89_storage`. Add `--root .cache/binary` to rehash fixtures and reconstruct the function inventory and return addresses. Pass `--reports outputs/sm89-storage` to audit the new files after running both versions. The [audit](verify_sm89_storage.py) checks the recorded coverage and counts and requires both builds to agree. The [atomic control](BINARY.md#atomic-addition-and-the-strict-audit) checks primary 150 separately.
