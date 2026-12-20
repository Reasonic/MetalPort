# All 400 fixed CUDA kernels run from machine code on M5

MetalPort ran **400/400 standalone SM89 cubins** and the same **400/400 machine-only fatbins** on the Apple M5. That completes [U17-B](../../CHECKLIST.md). Both builds retained all [394 previous passes](SM89_STORAGE.md) on identical files and inputs. The translator did not receive CUDA source or embedded PTX for these two layouts.

This is a test of individual kernels built with CUDA 12.6. **U17 remains partial.** Other architectures, arbitrary machine instructions, linking and the CUDA driver are outside the test. An NVIDIA GPU is still needed to compare device results and failure behavior for U17-C. The [timestep sweep](#timestep-precision) also found small differences from the high-level PyTorch reference.

## What changed

| Fixed image | Workload | What the compiler now checks |
| --- | --- | --- |
| Primary 55 | llama.cpp timestep embeddings | Resolve a relocated constant object and bound private memory using the recorded frame size. Preserve wide signed values during trigonometric range reduction. |
| Primary 65 and 159 | TensorRT point-cloud features | Translate shared-memory compare-and-swap and the caller's retry loop. Use an atomic read for a matching initial guess. |
| Primary 162 | Caffe local response normalization | Track a conditional pointer through a join and rebuild it from a single proven parameter and displacement. |
| Primary 165 | CNTK max-pooling gradients | Track carry from a discarded low word. Check the rematerialized offset before using the saved high half. |
| Reserve 63 | CNTK row stacking | Follow one level of aligned pointers to FP32 input buffers. Keep each member's bounds. |

The changes live in the [SM89 loader](../../metalport/compiler/sass.py), [control-flow translator](../../metalport/compiler/sass_cfg.py), [pointer analysis](../../metalport/compiler/sass_tables.py), [PTX frontend](../../metalport/compiler/ptx.py) and [LLVM backend](../../metalport/compiler/ir.py). The compiler does not select implementations by these kernel names or field IDs. The TensorRT cases run individual CUDA kernels. MetalPort cannot load a serialized TensorRT engine.

## How much ran

These are per-build counts on macOS 26.6.2 with PyTorch 2.9.1 and 2.14.0. Both used the 0.33.0 development tree with implicit MPS CPU fallback disabled. The [reports](../../evidence/field/sm89-final/) identify the same runtime by its SHA-256 digest. The primary and reserve panels each contain 200 distinct entries.

| Check | Numerical launches | Rejected short buffers | Largest absolute error |
| --- | ---: | ---: | ---: |
| [Five layouts](BINARY.md), original seeds | 4,030 | 4,635 | 0.000003815 or less |
| Extracted wheel, fresh seeds | 4,030 | 4,635 | 0.000003815 or less |
| [All 400 entries](sm89_final.py), 16 additional seed pairs, both machine layouts | 25,792 | 29,714 | 0.000007630 or less |
| Six additions, 512 further seed pairs, both machine layouts | 12,288 | 12,288 | 0.000000954 or less |
| [Shape and range tests](sm89_boundaries.py) | 806 | 806 | 0.00001525 or less |

Repeated launches reuse the same 400 images. Seeds vary inputs where the original generator uses randomness. These totals cannot establish a success rate on unseen binaries or predict end-to-end model speed.

The shape tests include 1–64 points per pillar, 1–127 channels, even and odd normalization windows, tied pool maxima, up to ten source buffers, padded embeddings and large signed angles. The tests reject 17 malformed binaries. They also check rollback after a shared-memory hazard, a mismatched address half, an out-of-bounds private load and a shortened input-table member.

**Atomic ordering.** Primary 150 accumulates floating-point values in an order that can vary. We repeated four trials in each of five layouts 4,096 times per build and seed, or 81,920 launches per control. The original seed showed more than one maximum error in each layout. The [existing verifier](verify_binary.py) checks observed maxima against those histograms. The wheel seed showed one maximum per trial. The wheel therefore passed the ordinary strict layout comparison, and the audit separately checks every repeated value.

## Did the internal functions run?

The loader found **78 images with 108 internal function bodies and 259 direct calls**. All 78 passed the original field test. To distinguish successful compilation from an executed call, the [diagnostic](sm89_continuations.py) changes one expected return address at a time. A device assertion witnesses the return. Every unmodified launch must separately match the CPU reference.

| Input or diagnostic | Additional sites reached | Cumulative |
| --- | ---: | ---: |
| Ordinary field inputs | 18 | 18 |
| Extra shapes, operand ranges, optional buffers and smaller grids | 64 | 82 |
| [Zero and sparse inputs](sm89_values.py) with original control flow | 30 | 112 |
| Instrumented copies selecting the slow path for the remaining cases | 147 | 259 |

**112/259 sites were reached through inputs alone.** For the first two rows, the diagnostic also tested 177 skipped paths by making their skip conditions false in the lifted program. Those variants were checked against the CPU before probing each return. The third row independently reached 30 of those sites without overriding the branch. That leaves 147 sites observed only in instrumented copies. The forced runs do not count toward 400/400.

The tests include embeddings with padding, with sequence lengths only, and with neither buffer. They also exercise the two TensorRT kernels with zero, subnormal and large coordinates. All seven returns in the three newly passing images that contain device functions were observed through ordinary or targeted inputs.

Across the 78 images with device functions, inputs alone reached every return site in 33 images, some sites in 13 images and none in 32 images. Two of those 32 images account for 32 of the remaining 147 sites, with 16 each in the masked attention transpose and positional embedding kernels.

## Arithmetic and corrupted returns

The [device-function tests](sm89_calls.py) rerun five separately assembled kernels from the [earlier panel](SM89_CALLS.md) with a new random seed. The fixed edge values stay in the input set. Each build checks 25,165,824 signed and unsigned 64-bit quotients and remainders, 6,299,136 FP32 divisions and 393,216 directed fused multiply-add results. The fused multiply-add test uses PTX. Integer comparisons use Python arithmetic. Floating-point comparisons check bits, including signed zeros and infinities, and compare NaNs by category.

Both builds passed all **31,858,176 comparisons** at seed 731167. Three field kernels also ran with a corrupted return address. Each rejected all four wide inputs without changing caller storage and accepted a small input that skips the call. These probes are separate from the 400 original kernels.

## Timestep precision

The [precision sweep](sm89_precision.py) uses every integer timestep from 0 through 999 at nine widths from 64 through 4,096. Each layout produced 9,216,000 output values. The comparison changes only the base-2 exponential in the generated Metal code. It retains the original flush-to-zero checks and the field tolerance of `atol=rtol=3e-5`.

| Values outside tolerance, per layout | Metal `precise::exp2` control | [Compensated EX2](../../metalport/compiler/exponential.py) |
| --- | ---: | ---: |
| High-level CPU PyTorch embedding | 26,030 | 9,442 |
| CPU calculation with the binary's rounded range reduction | 25,539 | 0 |

The updated path reduced high-level mismatches by **63.7%**. About **0.10%** of values still missed tolerance. The largest absolute difference was 0.00006104. At timestep 999, a separate padded test missed the high-level tolerance at seven of 18 widths. Both tests retain the discrepancies in the reports.

The binary computes a frequency using two rounded fused operations before EX2. PyTorch uses a direct exponential. A difference of one float step can grow when multiplied by a large timestep before computing sine and cosine. The [second CPU calculation](sm89_boundaries.py) reconstructs those intermediate rounding steps. Its largest absolute difference from Metal was under 0.000000060. This helps locate the discrepancy. It cannot establish bitwise agreement with NVIDIA hardware.

A separate test of 8,388,608 inputs compared EX2 against a CPU double-precision calculation rounded to float. The control differed on 2,586,829 values and the compensated version on four. No difference exceeded one float step. This measures precision only.

## Regression tests

| PyTorch | Full source suite | Selected tests against the wheel |
| --- | ---: | ---: |
| 2.9.1 | 1,159 passed, 1 skipped | 299 passed |
| 2.14.0 | 1,116 passed, 44 skipped | 298 passed, 1 skipped |

Neither suite had failures. Skips reflect native stream pools, runtime version checks and optional model, video or ONNX dependencies. The wheel suite overlaps the source suite. A separate clean build matched both reported runtime hashes and passed all 49 tests from `test_field`, `test_sass_final` and `test_sm89_final_evidence` on each build.

The original narrowing test also failed on the previous revision. It expected rejection after the compiler had gained IEEE conversion support. The [updated test](../../tests/test_field.py) checks the resulting FP32 bits against PyTorch for finite inputs, overflow, underflow and signed infinities. It compares NaNs by category.

## Reproduce

Build the [binary fixtures](BINARY.md#reproduce-the-test) first. Run the following in each PyTorch environment from the repository root. The local files under `.cache` include third-party binaries and are excluded from the repository.

```sh
export PYTORCH_ENABLE_MPS_FALLBACK=0
v=$(python -c 'import torch; print(torch.__version__)')
out="$PWD/outputs/sm89-final"
mkdir -p "$out"
python -m benchmarks.field.binary "$out/binary-$v.json" --seed 984173
python -m benchmarks.field.binary_order "$out/binary_order-$v.json" --seed 984173 --repeat 4096 --machine
python -m benchmarks.field.sm89_loops "$out/sm89_loops-$v.json" --seed 812143
for test in sm89_final sm89_boundaries sm89_continuations sm89_values sm89_precision
do
  python -m "benchmarks.field.$test" "$out/$test-$v.json"
done
```

Generate the five additional division and remainder fixtures once with the [CUDA 12.6 assembler](SM89_CALLS.md#reproduce). With the resulting files in `.cache/call-probes`, repeat the arithmetic tests in each environment.

```sh
python -m benchmarks.field.sm89_calls .cache/call-probes --seed 731167 --cases 24576 --dest "$out/sm89_calls-$v.json"
```

Build a wheel once. Use a new extraction directory to avoid stale files, and put it ahead of the checkout for both fresh-input runs.

```sh
pkg=$(mktemp -d)
python -m pip wheel --no-deps --no-build-isolation --no-index -w "$pkg" .
python -m zipfile -e "$pkg"/*.whl "$pkg/installed"
(
  export PYTHONPATH="$pkg/installed:$PWD${PYTHONPATH:+:$PYTHONPATH}"
  python -P -c 'import metalport; print(metalport.__file__)'
  python -P -m benchmarks.field.binary "$out/wheel_binary-$v.json" --seed 832110
  python -P -m benchmarks.field.binary_order "$out/wheel_order-$v.json" --seed 832110 --repeat 4096 --machine
)
```

To check the archived reports offline, run `python -m benchmarks.field.verify_sm89_final`. To verify newly generated reports from both builds and rehash the fixtures, run `python -m benchmarks.field.verify_sm89_final --reports "$out" --root .cache/binary`. The audit pins these M5 measurements, including the numerical discrepancies and observed return counts. Other devices or software versions may give different measurements.
