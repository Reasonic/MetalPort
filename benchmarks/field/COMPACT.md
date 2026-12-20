# 200 compatibility rounds on Apple M5

**All 200 new cases went from rejected to passing.** MetalPort also ran 55 more kernels directly from NVIDIA machine code. Three checklist items gained coverage. All three remain partial.

| Check | Before | Current | Remaining gap |
| --- | ---: | ---: | --- |
| U11 · Dynamic state updates | 0/100 | 100/100 | General GPU capture and unrestricted state |
| U07 · Fused score expressions | 0/100 | 100/100 | Arbitrary fused programs and exact forced fusion |
| U17 · SM89 without PTX | 72/400 | 127/400 | 273 rejected files and NVIDIA driver comparison |
| U17 · Embedded PTX | 400/400 | 400/400 | Other binary formats and arbitrary modules |

Each numbered round combines one new replay or attention case with checks on the same numbered primary and reserve CUDA fixtures, using zero-based fixture IDs. The cases share compiler and runtime changes. The 400 kernels come from the existing [field corpus](README.md#cuda-panels). The test measures compatibility, with no speed claim or estimate of general model coverage.

The [evidence directory](../../evidence/field/compact) contains results from source on macOS 26.6.2 with PyTorch 2.9.1 and 2.14.0. Automatic MPS CPU fallback was disabled. The archived runtime from `deebd68` rejected each new case with `Unsupported` on both builds. The final runtime passed every case on each build with seeds 682309 and 901037, offset by the round number. The targeted regression run covered 231 tests per build. PyTorch 2.9.1 passed 230 and skipped one native stream test. PyTorch 2.14.0 passed 227 and skipped four version-specific tests.

## Replay

[Rounds 1–100](compact.py) cross 20 update programs with dense, transposed, stepped, unbound and diagonal views. Boolean selection and `nonzero` produce 0, 1, 7 or 16 active entries. The query length varies from 1 to 4. The first implementation rejected transposed state in journal mode. Tracking the exported transpose through the ownership check fixed all 20 such cases.

Each test runs both staged and journal modes. An out-of-range read after two writes must restore the entire bank and counter. A valid retry must agree with eager CPU within `atol=rtol=2e-6`. The test clears the original buffers before checking the returned values for unintended aliases. Across two builds and two seeds this gives **3,200 successful replays and 3,200 rollbacks**.

The [write implementation](../../metalport/graph_state.py) checks mask shape, source length, ownership, bounds and duplicate destinations. Repeated flat indices require accumulation. Selected noncontiguous writes use temporary storage. Some guards synchronize with the host. This still uses PyTorch dispatch and does not cover general concurrent command capture.

## Attention

[Rounds 101–200](composed.py) cross 20 score expressions with grouped heads, learned head biases, causal masks, a log-sum-exp loss and additive biases. The [compiler](../../metalport/compiler/score_decompose.py) expands FX expressions before generating the Metal forward and derivative code. This lets the same machinery handle combinations of activations, interpolation, scaled arithmetic, small integer powers and log-add-exp. The [tie test](../../tests/test_composed.py) checks mixed curvature at equal inputs.

| FP32 Metal against CPU FP64 autograd | Largest absolute difference across all runs, rounded up |
| --- | ---: |
| Attention output | 1.48e-7 |
| First derivatives | 5.81e-8 |
| Hessian-vector products | 5.10e-8 |

The comparisons use `atol=rtol=3e-5`. For hard sigmoid the CPU reference checks the piecewise expression against the native forward function and differentiates that expression because the native backward lacks a second derivative. This panel uses finite inputs and traceable scalar expressions. Dynamic exponents, in-place score operations and arbitrary CUDA kernels remain outside its scope.

## Machine code

The [five-layout rerun](BINARY.md) checked the hashes and identities of all 400 kernels. All 72 previous standalone passes survived. Both builds accepted the same 127 kernels in standalone and machine-only containers. The [translator](../../metalport/compiler/sass.py) now reads selected 12-byte records, validates exit tables, supports bounded conditional paths and handles more integer, floating-point and row-address operations. The biggest remaining rejection group is the code or symbol table check, affecting 117 files.

The [paired check](compact_binary.py) used two further input seeds, 410873 and 410874. It retried every standalone binary and checked the first rejection before explicitly loading a separate PTX file for each unsupported entry. Only the 127 standalone passes count toward U17-B. Each build completed **806 launches and 929 short-buffer checks**. Changing one exit offset at a time on 108 two-exit and 19 three-exit kernels produced **273 rejected mutations** per build. No NVIDIA device was used.

## Pythia

The [pinned Pythia-160M checkpoint](transfer-lock.json) reproduced two known generation differences. Each run used eight trials with an FP32 cache, variable prompt lengths and batches of one to three. The reference was eager cached inference on the same device. Automatic routing kept native SDPA at all 12 sites. It matched logits and cache values exactly on **784/784 steps**. Forced fusion still missed one token on each build.

| PyTorch | Seed | Capacity | Decode steps per trial | Automatic token matches | Forced fusion |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2.9.1 | 82398 | 128 | 72 | 1,095/1,095 | 1,094/1,095 |
| 2.14.0 | 82218 | 256 | 24 | 375/375 | 374/375 |

Five [exploratory variants](../../evidence/field/compact/alternatives.json) tried native or compensated score evaluation and longer direct reductions with earlier normalization, serial dot products or both. None passed both controls. Those runs used development overrides, and the recorded runtime digest identifies the underlying source tree. They are separate from the audited runs. The default attention policy and acceptance thresholds are unchanged.

## Reproduce

Run from the repository root with the compiler dependencies installed. Audit the checked-in results offline with `python -m benchmarks.field.verify_compact`. Add `--root .cache/binary` to rehash local fixtures. The audit checks both builds, the archived failures, both seeds, the binary pass sets, the paired checks and Pythia controls.

```sh
export PYTORCH_ENABLE_MPS_FALLBACK=0
out=$(mktemp -d)
python -m benchmarks.field.compact "$out/panel.json"
python -m benchmarks.field.compact "$out/second.json" --seed 901037

base=$(mktemp -d)
git archive deebd68 metalport | tar -xf - -C "$base"
PYTHONPATH="$base:." python -P -m benchmarks.field.compact "$out/before.json" --baseline
```

For the kernel checks, [build the binary fixtures](BINARY.md#reproduce-the-test) first. The independent repeated-launch control addresses floating-point atomic order on primary kernel 150.

```sh
python -m benchmarks.field.binary "$out/sm89.json" --seed 984173
python -m benchmarks.field.binary_order "$out/order.json" --repeat 256 --seed 984173
python -m benchmarks.field.verify_binary "$out/sm89.json" --root .cache/binary --atomic-order "$out/order.json"
python -m benchmarks.field.compact_binary "$out/sm89.json" "$out/pairs.json"
```

For Pythia, select the seed, steps and capacity from the table. The example uses 2.9.1. Omit `--fetch` if the pinned weights are cached. Remove `--auto` to reproduce the failing forced-fusion control, which saves the result and exits with status 1.

```sh
python -m benchmarks.field.cache_decode "$out/automatic.json" neo --trials 8 --impl sdpa --journal --steps 72 --capacity 128 --seed 82398 --auto --fetch
```
