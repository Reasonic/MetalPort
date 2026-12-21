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

## What remains

**82 of the original 90 bitwise OR guards** still need an input or proof. The [second panel](return_panel.py) tested all 111 remaining sites across 34 images. Both builds passed 140 additional numerical launches each. A second run checked each image's remaining return addresses together without forcing any branch. None fired.

The [dependency analysis](return_slice.py) follows register definitions and controlling branches, including joins and loop backedges. Of the 111 sites, 90 have no global-memory read in the translated slice and 21 have a potential memory dependency. These 90 differ from the original OR group. Changing data alone is unlikely to help the former group. The search needs different launch geometry, scalar arguments or pointer configurations. A dependency classification alone cannot establish impossibility.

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
