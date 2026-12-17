# Smaller weight caches on Apple M5

[Model timings](../../PERFORMANCE.md#compact-projections-on-m5) · [How to enable packing](../../GUIDE.md#pack-weights-for-repeated-generation) · [Regression tests](../../tests/test_linear_cache.py)

## Optimization log

Each row tests a design decision. Related experiments share a script and control. The first 11 rows compare isolated kernels with the v0.29 BF16 projection. The remaining rows compare with native FP32 PyTorch MPS or the stated model baseline. Ratios divide control time by candidate time. A value above one means the candidate finished sooner.

| Round | Experiment | M5 result and decision |
| ---: | --- | --- |
| 1 | [Thread groups](../../evidence/round131/sweep.json) | 64 and 256 threads won on only three and two of seven shapes. Keep 128. |
| 2 | [Reuse input across output rows](../../evidence/round131/sweep.json) | Two and four rows per SIMD group gave median ratios of 0.994× and 1.007×. Keep one row. |
| 3 | [Expand BF16 bits explicitly](../../evidence/round131/sweep.json) | 0.993× at the median. Keep native conversion. |
| 4 | [Unroll the dot loop](../../evidence/round131/unroll.json) | Four iterations gave 1.024× at the median in both sweeps. Use four on the wide path. |
| 5 | [Compile per width](../../evidence/round131/unroll.json) | Fixed width with eight iterations gave 1.034×. Keep dynamic width to avoid another compilation for each width. |
| 6 | [Split sign and mantissa from exponents](../../evidence/round131/storage.json) | Four weights occupy six bytes instead of eight. The first compact prototype won on all seven shapes. |
| 7 | [Move the exponent window](../../evidence/round131/storage.json) | Base 111 had the strongest minimum ratio at four iterations, 1.217×. Base 110 had a slightly higher median. |
| 8 | [Tune compact unrolling](../../evidence/round131/storage.json) | One, four and eight iterations at base 111 achieved median ratios of 1.246×, 1.290× and 1.268×. Use four. |
| 9 | [Interleave codes](../../evidence/round131/layout.json) | Interleaving helped the median but lowered the minimum from 1.168× to 1.142×. Keep two simple planes. |
| 10 | [Shift reconstruction and fixed strides](../../evidence/round131/layout.json) | Neither won across all shapes. Keep the original bit operations and dynamic stride. |
| 11 | [Bound FP32 source reads](../../evidence/round131/density.json) | Forcing one extra read every 32 vectors slowed six shapes. At one per 128, all seven still won. Above that threshold, try BF16 with a new exactness check. |
| 12 | [Fuse bias](../../evidence/round131/batch.json) | 2.76× median against native MPS with bias. Read the current bias in the output step. |
| 13 | [Allow aligned input slices](../../evidence/round131/batch.json) | 2.53× median on views. Retain the alignment and contiguity requirements. |
| 14 | [Reuse weights across inputs](../../evidence/round131/batch.json) | Batches of two, four and eight vectors reached 2.53×, 2.43× and 2.00× at the median. Compile only requested variants. |
| 15 | [Full Qwen2.5 decode](../../evidence/round131/pre-qwen.json) and [bias follow-up](../../evidence/round131/bias-qwen.json) | Warm compact runs took 82.59 and 79.46 ms respectively. These were separate comparisons with v0.29. The four-model study below measures the final kernels. |

## Installed package

The [wheel benchmark](../../evidence/round131/integrated.json) exercised 56 combinations of seven matrices, four batch sizes and bias on or off. Each used an aligned input view. All matched native MPS bit for bit and had a faster median with the warm cache. The median of the 14 speed ratios per batch size was 2.57× for one vector, 2.52× for two, 2.51× for four and 2.03× for eight. The full range was 1.57–3.61×. This test includes Python dispatch and excludes session setup.

The wheel and source each passed 627 tests and [400 compiler checks](../../evidence/round131/compatibility.json) with seed 131029 and implicit CPU fallback disabled. [Transformers generation](../../evidence/round131/generate.json) produced the same 32 IDs and logits hash with packing on and off. The [default benchmark](../../evidence/round131/m5.md) reproduced the v0.29 FastWan MP4 hash.

The model study and installed projection checks used the release candidate with runtime hash starting with `dac061d7f9`. Only the help text for `--pack-linear` changed in the packaged runtime afterward. The final CLI, regression, compiler and community checks use the updated build.

## Reproduce

Use the [pinned Python environment and four checkpoints](../round129/README.md) in a trusted checkout with the v0.29 tag. The projection suites need all four checkpoints. The model comparison accepts one at a time. Start at the repository root with fresh output paths.

```sh
set -e
export PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1
mkdir -p outputs/compact/v029
git show v0.29:metalport/linear_cache.py > outputs/compact/v029/linear_cache.py
git show v0.29:metalport/linear_cache.metal > outputs/compact/v029/linear_cache.metal
python -m unittest discover -s tests -p test_linear_cache.py
for experiment in sweep unroll storage layout density batch integrated
do
  python "validation/round131/$experiment.py" "outputs/compact/$experiment.json"
done
for model in qwen qwen3 llama gemma
do
  python validation/round131/compare.py "$model" outputs/compact/v029 "outputs/compact/$model.json"
done
```

To check the saved output hashes and recompute the medians without a GPU, run the [report script](report.py). Replace the paths with your own comparison files to summarize a new run.

```sh
python validation/round131/report.py evidence/round131/qwen.json evidence/round131/qwen3.json evidence/round131/llama.json evidence/round131/gemma*.json
```

## What was timed

[Isolated tests](sweep.py) use seven real matrices from four pinned checkpoints with generated FP32 inputs. Each pair runs two warmups and six measured rounds alternating order. Each round synchronizes around 32 calls, or four for the two largest matrices. The final output in each group must match native MPS bit for bit. The compact prototypes use separate buffers. The runtime puts both planes in one allocation. The [installed route](integrated.py) also counts Python dispatch and uses new inputs each round. Single-layer timings exclude packing and should not be extrapolated to complete models.

[Model tests](compare.py) reuse the [balanced comparison](../round130/compare.py) with SHA-256 checks on both v0.29 cache files. The model, prompt cache, FP32 activations and starting token are shared. Each ordering of three paths runs once after warmup. A fresh weight cache includes preparation and checks. A warm cache reuses those weights. Neither timer includes shader compilation, loading, prefill or copying the prompt cache. They include all eight forward passes, greedy choices and final synchronization. Gemma uses regular SDPA. The other three models use the compiler and KV reservation on both MetalPort paths.

Every run checks finite logits, identical greedy tokens and relative L2 error below 0.0001 against native MPS. The logits must also match the recorded hash for the corresponding implementation. The first and last trials check the final KV cache. A separate 64-token continuation compares full logits, generated IDs and final cache with packing enabled and disabled. The [CLI test](../round129/generate.py) uses Transformers generation for 32 tokens. These checks cover the reported device, versions and inputs.
