# M5 follow-up on the six open compatibility tests

[Plan](../../COMPATIBILITY_PLAN.md) · [Previous run](LOCAL30.md) · [Measurements](../../evidence/field/close6/) · [Offline verifier](verify_close6.py)

Four more checks passed, bringing the local plan to **28/30**. U11.7 and U17.2 remain open. With the separate offline assembly task, **29/51** subtasks are complete. The project still has **23 verified, 8 partial and 2 blocked** parent milestones.

The machine was an Apple M5 running macOS 26.6.2. Implicit CPU fallback was disabled. We used PyTorch 2.9.1 with Transformers 4.57.3 and PyTorch 2.14.0 with Transformers 5.25.1. All numerical thresholds stayed in place. The [wheel manifest](../../evidence/field/close6/manifest.json) records the installed runtime and tests. The GPU experiments measure correctness. No throughput improvement is claimed.

| Installed wheel | Passed | Skipped | Failed |
| --- | ---: | ---: | ---: |
| PyTorch 2.9.1 | 1,297 | 9 | 0 |
| PyTorch 2.14.0 | 1,288 | 18 | 0 |

## U11.7 · Explicit replay passes, CUDA comparison open

[CommandGraph](../../metalport/graph_commands.py) records zero fills, device copies and pure fixed ATen graphs. It orders cross-queue reads and writes by overlapping storage ranges, checks bindings before submission and retains buffers until reset. The [three-queue test](../../tests/test_command_graph.py) copied one half of a tensor while clearing the other, ran a dependent graph and copied its result. All [24 snapshots](../../evidence/field/close6/commands.json) matched. The test forbids a global MPS synchronize during submission. Overlapping copies, strided destinations and a reset subgraph were rejected.

This requires the verified 2.14 native queue bridge. Explicit replay has no general capture of external GPU commands, arbitrary host callbacks or rollback for already submitted work. The [earlier branch and pool checks](LOCAL30.md) still apply. The Mac exposed zero CUDA devices. The portable comparison below checks outputs only. NVIDIA stream traces and alias, lifetime and failure comparisons are still needed.

## U07.2 · Forced Pythia generation passes

The [pinned Pythia-160M-deduped](transfer-lock.json) model ran in FP32 with the same cached eager reference on each build. Each combination used eight trials per seed. One pass fed both sides the same prefixes and a second fed each decoder its own generated tokens. Automatic mode ran independently as a control. The [per-trial results](../../evidence/field/close6/generation.json) omit timing arrays.

| PyTorch | Seeds | Capacity / steps | Forced, same prefixes | Forced, independent | Automatic, independent |
| --- | --- | --- | ---: | ---: | ---: |
| 2.9.1 | 82398, 494803, 117913 | 128 / 72 | 3,285/3,285 | 3,285/3,285 | 3,285/3,285 |
| 2.14.0 | 82218, 494803, 117913 | 256 / 24 | 1,125/1,125 | 1,125/1,125 | 1,125/1,125 |

Every logit and cache comparison was exact. The original independent 2.14 run improved from 371/375 to 375/375. The baseline for this test is cached eager MPS. It cannot establish uncached equivalence or quality for other precisions.

PyTorch 2.9.1 used the bounded product implementation. On 2.14 the [direct Metal route](../../metalport/compiler/wheel_attention.py) compiled the installed PyTorch prefill and decode templates and recorded 14,400 dispatches across the six forced runs. These are PyTorch's kernels. The route checks the build revision and header hashes, and covers masked FP32, equal head counts, dimension 64, fewer than 1,024 keys and at most 1,048,576 scores. The tests include noncontiguous tensors, fully masked rows and a changed default dtype. Automatic routing was left unchanged.

## U03.1 · Upstream inference paths pass

* [PyTorch Cluster](https://github.com/rusty1s/pytorch_cluster/tree/e9a855c284b45edcbf0282cf70ac09bee0ce4e49) and [SplineConv](https://github.com/rusty1s/pytorch_spline_conv/tree/b2360d5f271490c75f30e633e7da654fe6be0071) previously failed at CUDA metadata generation. Their upstream CPU builds provide registration and the reference on macOS. MetalPort [dispatches four registered operations](../../metalport/registered_geometry.py) to MPS tensor math, with host validation and control metadata. [Grid, radius, spline basis and full spline convolution](geometry_ops.py) passed 162 checks across both builds with 216 MPS operator calls. Maximum absolute error was 1.44e-6 or less. CUDA-only setup still requires a toolkit. These two packages use decompositions.
* A separate [fast-transformers checkout](https://github.com/idiap/fast-transformers/tree/2ad36b97e64cb93862937bd21fcc9568d989561f) exercised setup discovery, device routing and source translation. The CPU wheel omitted the CUDA files. We placed the original setup script and CUDA sources alongside the unchanged Python caller. The [sparse attention test](upstream_sparse.py) runs sparse dot product, softmax and sparse weighted average. Six shapes with random indices and repeated first or last indices passed on each build. All 72 CUDA calls took the LLVM-to-Metal route. Maximum absolute error was 3.82e-6 or less.

The comparison used absolute and relative tolerances of 1e-5. This covers inference on these inputs. Training, every package operator and arbitrary setup scripts remain outside this check.

## U02.3 · Batch copy and compute overlap passes

The [Metal harness](tiles/stage_trace.mm) dispatches the translated dot shader from two- and three-stage Triton exports. It uses hardware timestamp samples at blit and compute encoder boundaries. One queue with one slot is the serial control. Two queues with two or three slots exchange ready and recycle events. Changing FP16 integer operands and independent CPU products verified every FP32 output across 7,680 tiles, or 1,966,080 values. The harness also checked device error flags.

The [raw intervals](../../evidence/field/close6/stages.json) showed overlap in 8/8 staged trials and 0/4 serial trials. Total overlap ranged from 82,583 to 120,251 ns per ten-batch staged trial. This proves that copies for later batches overlapped earlier dispatches in the harness. Inside a translated kernel the async-copy lowering still executes synchronously. The result does not establish a faster end-to-end pipeline or change the default runtime.

## U17.4 · Two SM89 entry points pass

The [module reader](../../metalport/compiler/sass_module.py) resolves a linked SM89 image and a relocatable version with 11 relocations. The [CuPy client](bitops/client.py) selects both symbols, uses dynamic shared memory and exercises a shared helper and constant at sizes 1, 16, 32 and 64. All 32 checks passed across two formats and two builds. The [ABI check](../../evidence/field/close6/abi.json) verified parameter offsets against offline CUDA 12.6 tooling and rejected 17 malformed variants. Other architectures and NVIDIA fault behavior remain unverified.

## U17.2 · 134 of 259 returns reached with inputs

[Fourteen images](return_ranges.py) received new finite input ranges, including constant interpolation fields, coincident crop corners, scaled anchors and voxel dimensions. Each build passed 48 numerical launches. Three further extreme sigmoid inputs hit the wide-arithmetic guard and were excluded. Only after a successful unmodified numerical run did the test instrument the return target to detect traversal without forcing a branch.

Both builds reached the same 21 new sites. The previous 113 plus these 21 leave **125 diagnostic-only, zero proven unreachable**. Several guards test a sign bit or high word of a dimension or address calculation. A failed attempt with a small input cannot prove global unreachability. See the [2.9.1](../../evidence/field/close6/ranges-291.json) and [2.14.0](../../evidence/field/close6/ranges-214.json) logs.

The [remaining-site inventory](../../evidence/field/close6/guards.json) groups the translated predicates by instruction. **90 of 125** require a nonzero bitwise OR. Another 18 check a nonzero shift, sum or conversion. The other 17 use 11 unsigned comparisons, five combined predicates and one floating-point comparison. The [classifier](return_guards.py) stops at control-flow boundaries. Shared guard structure identifies where to look for caller constraints and does not establish a common cause.

## Reproduction

Run from the repository root. The first two commands use only Python's standard library and saved evidence.

```sh
python -S -m benchmarks.field.verify_local30
python -S -m benchmarks.field.verify_close6
export PYTORCH_ENABLE_MPS_FALLBACK=0
OUT=$(mktemp -d)
python -m unittest discover -s tests -v
python -m benchmarks.field.command_trace mps "$OUT/mps.json"
```

For the optional NVIDIA run, transfer the MPS result and run `python -m benchmarks.field.command_trace cuda cuda.json --compare mps.json`. That side has not been tested here.

Fetch the locked model with the [decoder runner](cache_decode.py) using `--fetch` on first use or place its files in `.cache/replay/neo`. Repeat with the seeds and settings in the table. Add `--independent` for free generation and both `--auto --independent` for the control, using a fresh output path each time.

```sh
python -m benchmarks.field.cache_decode "$OUT/paired.json" neo --trials 8 --impl sdpa --journal --seed 82218 --steps 24 --capacity 256
```

Set `SRC` to the parent of the three pinned source directories above. Use a clean environment per PyTorch build with build dependencies installed. For the binary and tile tests, follow the [offline fixture steps](LOCAL30.md) to prepare `EXPORTS`. The returns test requires the original [binary panels](BINARY.md) in `.cache/binary`.

```sh
PKG="$OUT/packages"
FORCE_ONLY_CPU=1 python -m pip install --no-build-isolation --no-deps --target "$PKG" "$SRC/pytorch_spline_conv" "$SRC/pytorch_cluster"
python -m pip install --no-build-isolation --no-deps --target "$PKG" "$SRC/fast-transformers"
cp "$SRC/fast-transformers/setup.py" "$PKG/"
cp "$SRC/fast-transformers/fast_transformers/sparse_product/"*cuda.cu "$PKG/fast_transformers/sparse_product/"
PYTHONPATH="$PKG:$PYTHONPATH" python -m benchmarks.field.geometry_ops "$OUT/geometry.json"
python -m benchmarks.field.upstream_sparse "$PKG" "$OUT/sparse.json"
python -m benchmarks.field.stage_trace "$EXPORTS" "$OUT/stages.json"
python -m benchmarks.field.module_abi "$EXPORTS" "$OUT/abi.json"
for image in linked relocatable
do
  python -m benchmarks.field.linked_client "$OUT/$image.json" --image "$EXPORTS/$image.cubin"
done
python -m benchmarks.field.return_ranges "$OUT/ranges.json"
python -m benchmarks.field.return_guards "$OUT/guards.json"
```
