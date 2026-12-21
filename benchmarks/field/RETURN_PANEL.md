# U17.2 · Which SM89 device returns can real inputs reach?

[Checklist](../../COMPATIBILITY_PLAN.md) · [Previous 125-site inventory](CLOSE6.md) · [Raw observations](../../evidence/field/u172/)

**148 of 259 returns** have input coverage, up from 134. The other **111** have diagnostic coverage only. A site is counted once across inputs, formats and builds. We retained the original image digests, numerical limits and MPS safety guards. This is a device-function benchmark on one Apple M5, with implicit CPU fallback disabled.

## Fourteen newly observed returns

| Pinned field images | Change to caller inputs | New returns |
| --- | --- | ---: |
| Primary 56 and 122 | Correlation backward with a unit window, nonzero displacement and valid negative intermediate coordinates | 8 |
| Primary 83 | Scale expansion with a single input tile, a small output and a 64-bit block length | 1 |
| Primary 62 and 139 | Odd spatial extents and even-width nanmedian rows with large finite gradients or values | 2 |
| Reserve 71, 137 and 159 | Small L2 norms, AdaDelta with small positive epsilon and scaled stochastic pooling | 3 |

The [witness runner](return_witnesses.py) first compares unmodified images with independent CPU outputs. Each build passed 20 cubin and 20 machine-only fatbin launches with zero maximum absolute error. Another 28 short-buffer controls per build checked safety. Only then did a diagnostic copy corrupt one expected return address at a time. A device assertion reveals traversal without overriding a branch. Both builds detected the same sites. The scale test exercises the kernel ABI independently of typical model block sizes.

Exploratory 3×3 correlation tests originally used a CPU reference with a different window origin. Matching the pinned source's coordinate convention resolved five comparisons. For primary 56 with displacement one and no padding, a negative source coordinate caused an out-of-bounds rejection. These exploratory cases contribute no coverage.

## Input search

**82 of the original 90 bitwise OR guards** did not fire. The [second panel](return_panel.py) tested all 111 remaining sites across 34 images. Both builds passed 140 additional numerical launches each. A second run checked each image's remaining return addresses together without forcing any branch. None fired.

The [dependency analysis](return_slice.py) follows register definitions and controlling branches, including joins and loop backedges. Of the 111 sites, 90 have no global-memory read in the translated slice and 21 have a potential memory dependency. These 90 differ from the original OR group. Changing data alone is unlikely to help the former group. The search needs different launch geometry, scalar arguments or pointer configurations. A dependency classification alone cannot establish impossibility.

## Which guards can fire?

The original **125** diagnostic-only sites split three ways. We observed **14** with new inputs. The [offline checker](return_bounds.py) ruled out **101** more for callers satisfying the contracts below. The last **10** are ruled out only for nine measured transpose configurations. All 111 remain in the diagnostic-only execution count.

| Original guard family | New GPU hits | Excluded under caller bounds | Excluded at nine shapes only |
| --- | ---: | ---: | ---: |
| Bitwise OR of two words | 8 | 72 | 10 |
| Other predicates | 6 | 29 | 0 |
| **Total** | **14** | **101** | **10** |

### What the checker establishes

For each pinned SM89 image the tool matches the translated PTX return checks to the original CALL offsets. It asks Z3 whether a lane can fall through the skip branch into a helper. A proof needs an unsatisfiable entry condition, a consistent abstract path to the guard and no alternate entry into the skipped region. The checker removes only proved edges from a private control-flow graph. It leaves MetalPort's execution, compiler optimizations and safety checks unchanged.

Missing values are unconstrained. The checker verifies proposed loop facts at entry and on every backedge across **18 loop headers**. Two mutations to primary 169 changed the initial high word and the loop update separately. Both failed induction. All eight correlation sites already reached with displacement one remained possible. A solver timeout aborts report generation.

### Caller assumptions

- Launches and each materialized buffer are limited to 2²⁶ threads or elements, respectively, by [MetalPort's launch checks](../../metalport/compiler/launch.py). The caller must supply consistent, positive dimensions. The [ledger](../../evidence/field/u172/bounds.json) lists groups of zero-based argument indices whose products must fit. An unrestricted scalar or a deliberately inconsistent caller may fall outside this domain.
- Primary 104 uses its documented 128-thread block. Correlation displacement is nonnegative and its divisor positive, both at most 2²⁶. Sparse counts and offsets must lie between zero and 2²⁶. Relative bias requires at least four buckets and a positive maximum distance.
- The floating-point checks use finite nonnegative variances, at least two samples for the unbiased variance case, and a finite nonnegative exponential before widening in sigmoid. Resize scales are between 2⁻²⁶ and 2²⁶ with reciprocal magnitudes at most 2²⁷. The proof uses conservative magnitude bounds for the refinement. These are conditional input and arithmetic assumptions. The checker cannot infer every buffer's contents from a recorded shape.
- The analysis concerns the translated instructions. It cannot certify equivalence with an NVIDIA GPU or arbitrary CUDA binaries.

### The ten unresolved general cases

All ten are in primary 78, the masked BSNH to BNSH attention transpose. Its scalar loop and four unrolled copies each have two guards involving a remainder. Subtracting a quotient times a dimension should leave a nonnegative result, but the machine code estimates the quotient using an approximate reciprocal and corrects it. A proof for arbitrary dimensions must account for that rounding.

The checker evaluated each reciprocal with the nearest FP32 result and both adjacent words, independently. It proved the ten skip conditions for each of the nine recorded launch configurations with sequence lengths **7, 9, 11, 13, 17, 63, 127, 512 and 1,024**. The ledger records sequence length, head count, head size, total elements and grid stride, in that order. The other six guards in this kernel already pass with symbolic dimensions.

The [five additional M5 tests](return_transpose.py) use smaller grids than the tensor so lanes repeat the loop. They include odd dimensions, zero-length rows and up to 8,388,608 FP32 elements. Both PyTorch builds matched the CPU transpose and masking reference exactly in all five runs. The diagnostic copies detected no traversal of the 16 monitored guards. These measurements cover the attention transpose kernel alone.

## Reproduce

For a standard-library audit of the saved results run `python -S -m benchmarks.field.verify_return_panel`. For fresh execution, prepare the [pinned binary panels](BINARY.md) in `.cache/binary`. Use the two environments from the [earlier run](LOCAL30.md), with their interpreter paths in `PY291` and `PY214`.

```sh
export PYTORCH_ENABLE_MPS_FALLBACK=0
OUT=$(mktemp -d)
"$PY291" -m benchmarks.field.return_witnesses "$OUT/2.9.1.json" --both
"$PY214" -m benchmarks.field.return_witnesses "$OUT/2.14.0.json" --both
"$PY291" -m benchmarks.field.return_panel "$OUT"
"$PY214" -m benchmarks.field.return_panel "$OUT"
```

Run `python -S -m benchmarks.field.verify_return_bounds` to check the saved counts, images and controls without PyTorch or Z3. To regenerate the extra GPU observations and rerun the solver, use the same environments and cached images. Z3 is an optional benchmark dependency.

```sh
"$PY291" -m benchmarks.field.return_transpose "$OUT/transpose-2.9.1.json"
"$PY214" -m benchmarks.field.return_transpose "$OUT/transpose-2.14.0.json"
"$PY214" -m pip install --target "$OUT/solver" z3-solver==4.14.1.0
PYTHONPATH="$OUT/solver:${PYTHONPATH:-}" "$PY214" -m benchmarks.field.return_bounds "$OUT/bounds.json"
cmp "$OUT/bounds.json" evidence/field/u172/bounds.json
```

The solver reads the checked-in panel and transpose signatures and hashes the cached binaries. Its output includes the translated instruction hashes so a translator change can be reviewed separately.
