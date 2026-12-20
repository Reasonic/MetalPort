# SM89 device functions on Apple M5

**303 of 400 machine-code kernels passed on both PyTorch builds.** The [previous run](SM89_CALLS.md) passed 277. The same binaries, inputs and CPU references now cover all 22 previously rejected kernels with recognized device functions, plus four kernels without them. All 277 earlier passes were retained.

| Fixed CUDA 12.6 panel | Previous | Current |
| --- | ---: | ---: |
| Kernels containing recognized internal functions | 49/71 | 71/71 |
| Standalone SM89 cubins | 277/400 | 303/400 |
| Machine-code-only fatbins | 277/400 | 303/400 |
| Embedded PTX, each of three layouts | 400/400 | 400/400 |

The 71 are a subset of the 400. Each layout uses the same kernels. Passing means the tested inputs matched CPU references within the [existing tolerances](BINARY.md#results-on-apple-m5) and short buffers were rejected without changing the original allocation. These measurements cover operator compatibility on macOS 26.6.2 with PyTorch 2.9.1 and 2.14.0. They provide no NVIDIA speed comparison or whole-model guarantee.

## What changed

- The compiler tracks register types along branches and checks them again across loop iterations. It can use a conditionally assigned word when the same unchanged predicate guarantees the value exists at the read. It rejects unresolved definitions.
- A conditional call that skips a loop backedge can exit the loop. A matching break and branch may leave the innermost reconvergence region. Indirect calls and recursive functions remain outside this subset.
- Address handling covers split carries, copied halves and conditional selection between two buffers. Each buffer keeps its own checked address. A mismatched upper word or a changed predicate fails validation.
- The translator can pack register words into doubles, perform selected double operations and round back to single precision. Conversion tests cover signed zero, subnormal values, rounding ties, infinities and NaNs. Arithmetic still has operation-specific limits.
- Validated machine images get a larger, bounded compilation budget for repeated inlining. User PTX retains its existing limits and a separate cache key.

The 22 additions include cache unpacking, relative attention bias, embedding lookup, antialiased resizing, pooling, correlation gradients and median selection. The other four are three power kernels and a local response normalization kernel. No fixture names or IDs enter the compiler.

## What actually ran

In the standard run, 13 of the 26 additions matched exactly. Their largest absolute error was 0.000000477 or less. A second run used 20 additional seed pairs across the two machine-code layouts, with implicit MPS fallback disabled.

| Verification per PyTorch build | Count |
| --- | ---: |
| Additional launches of the 22 kernels | 1,760 |
| Additional launches of the other four | 320 |
| Additional short-buffer checks | 2,480 |
| Largest absolute error across those replays | 0.000003815 or less |
| Previously verified loop stress cases repeated | 200 |
| Independent atomic-add observations across all five layouts | 81,920 |

**The inputs reached 9 of 129 newly probed call sites.** The [probe](sm89_paths.py) changes one expected return address at a time to an impossible odd byte offset. A device assertion shows that the kernel reached the corresponding return. Standard inputs reached two sites in antialiased resizing, four in nearest-neighbor resizing and two in relative attention bias. An extra test sent both negative and too-large column indices through the copy kernel, checked for positive infinity alongside valid columns, and reached a ninth return. The other 120 sites remain unobserved with these inputs. The [earlier 115 probes](SM89_CALLS.md) are a separate cohort.

U17-B still has **97 rejections**. The loader rejects 36 images and translation fails on 61. The largest loader group has 30 images outside the current single-entry executable check. The next translation groups include seven unsupported memory accesses and six inconsistent address states at joins. U17-C still needs comparisons on actual NVIDIA hardware.

The source tree and extracted 0.33.0 development wheel each passed 195 regression tests on PyTorch 2.9.1. On 2.14.0, each passed 194 and skipped one composition test requiring Transformers 4.57. The [new compiler tests](../../tests/test_sass_followup.py) include 65,536 conversion cases in each direction, checked by bits with NaNs compared by category.

## Reproduce

Run the [binary panel and independent control](BINARY.md#reproduce-the-test) first. The control uses 4,096 repetitions per input per layout. If a layout shows no variation in the atomic reduction, the existing audit requires a longer control run. Run each command in a fresh process for each PyTorch build.

```sh
export PYTORCH_ENABLE_MPS_FALLBACK=0
python -m benchmarks.field.sm89_helpers outputs/binary/helpers.json
python -m benchmarks.field.sm89_helpers outputs/binary/extra.json --additional
```

To audit the [archived results](../../evidence/field/sm89-helpers/) offline, run `python -m benchmarks.field.verify_sm89_helpers`. Add `--root .cache/binary` to hash the original images and recompute the call-site offsets from their instruction streams. The audit checks exact membership, the two layouts, repeated atomic results, probe outcomes and both builds. It leaves the [previous reports](../../evidence/field/sm89-calls/) intact.
