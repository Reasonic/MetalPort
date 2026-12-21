# U17.2 · Which SM89 device returns can real inputs reach?

[Checklist](../../COMPATIBILITY_PLAN.md) · [Previous 125-site inventory](CLOSE6.md) · [Raw observations](../../evidence/field/u172/)

**U17.2 passed within the field caller contracts.** All 259 sites are accounted for. **148 of 259 returns** have input coverage, up from 134. The other **111** have diagnostic coverage only. A site is counted once across inputs, formats and builds. We retained the original image digests, numerical limits and MPS safety guards. This is a device-function benchmark on one Apple M5, with implicit CPU fallback disabled.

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

Of the original **125** diagnostic-only sites, real inputs reached **14**. The [first solver](return_bounds.py) excluded **101** under documented caller bounds. The [general division proof](#why-the-ten-transpose-guards-stay-clear) covers the remaining **10** across the supported dimension range. All 111 remain diagnostic-only in the execution count.

| Original guard family | New GPU hits | First conditional proof | General division proof |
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

### Why the ten transpose guards stay clear

All ten sites belong to primary 78, the masked BSNH to BNSH attention transpose. Its scalar tail and four unrolled copies each have two guards. The kernel divides an output index by the number of elements per batch, then divides the remainder by the number of elements per head. Each guard would switch to a wide helper if the remainder or next divisor had a nonzero high word.

The [division checker](return_division.py) verifies the actual translated expressions against the following argument. It checks both loop entry bounds, the two orders of dimension multiplication, each correction branch, the high and low words of the subtractions and the skip predicates. The earlier [nine-shape check](../../evidence/field/u172/bounds.json) remains an independent regression test.

1. Let **B = 2³²**, **d** be any positive divisor up to 2²⁶, and **x** the nonnegative lane index below B/2. The [exhaustive sweep](return_reciprocals.py) rounds d upward to FP32 and checks the nearest FP32 reciprocal and both adjacent results. For each of those 201,326,592 cases it reconstructs the biased seed and refined multiplier **m**. Each satisfies **0 ≤ B − md ≤ 2d**. A separate Metal probe returned the nearest value for all 67,108,864 divisors on both PyTorch builds.
2. The uncorrected quotient is **q = floor(mx/B)**. Write **e = B − md** and **f = mx − qB**, with 0 ≤ f < B. Then **B(x − qd) = ex + fd**. The right side is nonnegative and strictly less than 2dB, so the initial remainder lies in **[0, 2d)**. It fits in one unsigned word. One conditional subtraction and quotient increment suffice. The second correction cannot overshoot.
3. The corrected remainder lies in **[0, d)**. Its high word is zero, and the same argument applies to the second division. The scalar tail combines both subtractions into one expression. Its two-word product gives the same remainder because elements per batch equal heads times elements per head. Each next divisor also fits in a positive signed word.

The proof covers the pinned translation under the caller assumptions above and the stated reciprocal envelope. Solver results were byte-identical across both environments. Altering the reciprocal bias, suppressing a correction, changing the tail coefficient or corrupting the final high word invalidated the proof. The sweep tests a Metal arithmetic primitive. It does not count as millions of kernel launches.

### End-to-end kernel checks

Nine configurations with sequence lengths 7, 9, 11, 13, 17, 63, 127, 512 and 1,024 passed the earlier shape-specific checks. Five included repeated loop iterations on the GPU. The [two larger cases](return_transpose.py) exercise per-batch and per-head divisors of **16,853,001** and **16,908,417** respectively. Both round down to FP32 before the kernel's upward adjustment. The largest case contains **33,816,834 FP32 elements**.

An initial grid of 381 blocks hit the per-thread step limit. The final tests use 16,381 and 16,384 blocks of 64 threads, with the original limit in force. Both builds matched the CPU transpose and masking reference with zero maximum absolute error. The diagnostic launches used a thread ID below every monitored address and detected no traversal of the 16 guards. These results cover this kernel alone.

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

Run `python -S -m benchmarks.field.verify_return_bounds` to check the saved counts, images and controls without PyTorch or Z3. To regenerate the extra GPU observations and rerun both solvers, use the same environments and cached images. Z3 is an optional benchmark dependency.

```sh
"$PY291" -m benchmarks.field.return_transpose "$OUT/transpose-2.9.1.json"
"$PY214" -m benchmarks.field.return_transpose "$OUT/transpose-2.14.0.json"
"$PY214" -m pip install --target "$OUT/solver" z3-solver==4.14.1.0
PYTHONPATH="$OUT/solver:${PYTHONPATH:-}" "$PY214" -m benchmarks.field.return_bounds "$OUT/bounds.json"
cmp "$OUT/bounds.json" evidence/field/u172/bounds.json
```

The first solver reads the checked-in panel and transpose signatures and hashes the cached binaries. Its output includes the translated instruction hashes so a translator change can be reviewed separately.

For the exhaustive reciprocal comparison and the two large kernel tests, keep the environment and output directory from the preceding commands.

```sh
for py in "$PY291" "$PY214"; do
    version=$("$py" -c 'import torch; print(torch.__version__)')
    "$py" -m benchmarks.field.return_reciprocals --metal "$OUT/reciprocal-$version.json"
    "$py" -m benchmarks.field.return_transpose --rounding "$OUT/rounding-$version.json"
    PYTHONPATH="$OUT/solver:${PYTHONPATH:-}" "$py" -m benchmarks.field.return_division "$OUT/division-$version.json"
    cmp "$OUT/division-$version.json" evidence/field/u172/division.json
done
```

The general checker repeats the CPU sweep and verifies the saved M5 probes. A different GPU may return a neighboring FP32 word. Compare its offset counts against the documented envelope separately.
