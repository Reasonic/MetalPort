# Indexed replay, attention masks and CUDA integer operations

The Apple M5 passed **50 of 50 selected cases** on both PyTorch builds. [Commit 855fb2f](https://github.com/Reasonic/MetalPort/commit/855fb2fa5d536b7dbb47b537f4583d75893bbe5a) rejected all 50. We selected these cases to reproduce known gaps, so the result measures regression coverage. It cannot estimate the success rate of a random CUDA application.

We counted one round per failing case, including failures addressed by the same compiler or graph change. Retries, seed changes, different launch widths and the model panel are separate validation.

| Rounds | Partial items | Change | Checks per build and seed |
| --- | --- | --- | --- |
| 1–15 | U11 | Indexed and masked updates, reductions and writes through views | 90 successful replays and 90 invalid reads with unchanged caller state |
| 16–31 | U07 | Integer and Boolean visibility expressions in grouped-query attention | 16 output tensors compared with CPU FP64 attention |
| 32–50 | U01 and U04 | Integer math, funnel shifts and conversions compiled through the CUDA and CuPy frontends | 38 launches and 9,994 bit-exact comparisons |

## Pretrained models

The [model runner](grouped_models.py) loads unmodified torchvision architectures with pinned, hash-checked weights. It places a classifier via MetalPort's CUDA compatibility layer and captures a dynamic MPS graph. The application pools the largest class probability for each group with `index_reduce_` and marks occupied rows with `index_fill_`. These are portable classifiers in a CUDA-oriented application. They do not depend on custom CUDA extensions.

Each graph was captured at batch two, then replayed at one, three and two. A deliberately invalid query after both writes tested rollback before every valid replay. The inputs were seeded synthetic 224 × 224 images. We compared all 1,000 logits and top-five indices with the original eager MPS classifier and computed grouped maxima independently on the CPU from its probabilities.

| Checkpoints | What happened |
| --- | --- |
| MaxViT-T, MNASNet 0.75, ShuffleNet V2 1.5×, EfficientNet V2 S | Passed on the first 2.9.1 run |
| RegNet Y 400MF, RegNet X 400MF, Swin V2 T, ConvNeXt Tiny | First failed the journal ownership check. The graph can now prove that arithmetic results and sliced clones belong to the current replay. |
| ConvNeXt Small, Swin V2 S, RegNet Y 800MF, EfficientNet B4 | Reserved until after the first eight. All four passed on the first run on both builds. |

On PyTorch 2.14.0, ConvNeXt Tiny also exposed a convolution layout query that forced the batch to two. For the tested channels-last convolutions, export now queries PyTorch with a fixed-size fake tensor and restores the symbolic batch dimension. The exported program runs native ATen convolution at the actual input size. No padding or model edits were required.

**Each build** ran 36 valid replays covering 72 images and 36 late failures across 12 checkpoints. Maximum absolute error was zero for logits and pooled probabilities. All top-five indices, occupancy flags and queried rows matched. These comparisons measure execution agreement on the same weights and inputs. There are no labeled accuracy or throughput measurements here.

## Boundaries and evidence

- **U11** uses a broadcast index view with MPS scatter reduction for vector indices. This covers mean, product, minimum and maximum, including repeated rows. PyTorch 2.9.1 lacked the native MPS index reduction on this host. The [replay checks](../../tests/test_indexed_replay.py) also exercise an out-of-place reduction on a nonleading axis, int32 indices, invalid writes, input ownership and overlapping windows. State still requires explicit mutable inputs. Guards use nonnegative indices. Overlapping unfold windows remain unsupported in journal mode.
- **U07** uses signed int32 coordinates, constant shifts from 0 through 31, positive constant divisors and typed logical operations. The largest absolute output difference across the four runs was **3.41 × 10⁻⁷ or less**. This exercises Boolean masks with negative relative positions, grouped heads and nonempty rows. It leaves arbitrary fused kernels open.
- **U01 and U04** compare 263 values per launch to Python integer and NumPy FP32 references. Inputs include ties, signed extrema, wraparound and shifts at and above 32 bits. The last two conversions initially failed because Clang folded a bit cast into a float store. MetalPort now checks the LLVM integer address calculation and scalar alias metadata to recover the int32 output type. Tests cover representable inputs, with no NVIDIA device execution. The [unmodified CuPy panel](../cupy/RESTORED.md) remains 199/200 because the last solver omits required behavior.

| PyTorch and torchvision | Baseline | Seed 491823 | Seed 809141 | Pretrained checkpoints |
| --- | --- | --- | --- | --- |
| 2.9.1 and 0.24.1 | [0/50](../../evidence/field/indexed/before-2.9.1.json) | [50/50](../../evidence/field/indexed/after-2.9.1.json) | [50/50](../../evidence/field/indexed/fresh-2.9.1.json) | [12/12](../../evidence/field/indexed/models-2.9.1.json) |
| 2.14.0 and 0.29.2 | [0/50](../../evidence/field/indexed/before-2.14.0.json) | [50/50](../../evidence/field/indexed/after-2.14.0.json) | [50/50](../../evidence/field/indexed/fresh-2.14.0.json) | [12/12](../../evidence/field/indexed/models-2.14.0.json) |

The wider targeted suite ran 262 tests per build. PyTorch 2.9.1 passed 261 and skipped one native stream-pool test. PyTorch 2.14.0 passed 260 and skipped two tests requiring Transformers 4.57. Every skipped test ran on the other build.

## Reproduce

Use an Apple Silicon Mac with MPS, Clang, the compiler extra and matching torchvision. Keep assertions enabled. The scripts reject implicit MPS CPU fallback. Reference calculations, export and validation use the host. The model command downloads weights from PyTorch on the first run.

```sh
python -B -m benchmarks.field.indexed after.json
python -B -m benchmarks.field.indexed fresh.json --seed 809141
python -B -m benchmarks.field.indexed single.json --only state/amax
python -B -m benchmarks.field.grouped_models .cache/grouped models.json --download
python -B -m unittest discover -s tests -p test_indexed_replay.py
```

To test the same [probes](indexed.py) on the pushed baseline, run from the updated checkout in the same environment.

```sh
mkdir -p .cache/indexed-baseline
git archive 855fb2f metalport | tar -x -C .cache/indexed-baseline
PYTHONPATH=.cache/indexed-baseline python -B benchmarks/field/indexed.py before.json --survey
```

[Current checklist](../../CHECKLIST.md#partial-items) · [Previous 50 cases](BRIDGES.md)
