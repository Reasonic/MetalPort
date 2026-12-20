# BF16 decoder replay on Apple M5

For padded prompts or requests of different lengths, use the separate [mixed-length decoder](MIXED_REPLAY.md#try-mixed-lengths). The measurements here cover the original path.

[Checklist](../../CHECKLIST.md) · [FP32 results](CAUSAL_REPLAY.md) · [Original failures](../../evidence/field/continuity/decode-controls.json)

**All 12 previously failing BF16 configurations passed.** The original fixed cache picked a different top token from uncached inference at **304 of 13,968** positions. Aligned replay matched all **13,968** on those same prefixes. All scores were finite and every BF16 value across the vocabulary matched. Letting the decoder choose its own continuation gave the same exact agreement on all **13,968** comparisons.

Each configuration has six trials. Each trial starts with a prefill and appends 96 tokens per sequence. Batches of one, two and three run twice each. A position here is one next-token decision for one sequence, including the decision after prefill. The replay and free-generation panels can share prefixes and are reported separately.

## Original configurations

The [reproduced baseline](../../evidence/field/bf16-replay/baseline.json) matches both the original choice counts and the worst relative L2 error for each checkpoint. The table compares fixed-cache generation with [aligned replay on identical token histories](../../evidence/field/bf16-replay/check.json). Each row has 1,164 decisions. The old quality gate required all choices and a worst per-step relative L2 error below 1.2%. The aligned error was zero throughout both panels. BLOOMZ used eager attention and the other eleven used SDPA.

| Key | Checkpoint | PyTorch | Capacity | Old misses | Worst old error | New misses | Prefix refreshes / 576 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `neo` | EleutherAI/pythia-160m-deduped | 2.9.1 | 192 | 138 | 34.095% | 0 | 20 |
| `gpt` | distilbert/distilgpt2 | 2.14.0 | 256 | 4 | 27.756% | 0 | 7 |
| `med` | openai-community/gpt2-medium | 2.9.1 | 320 | 17 | 242.624% | 0 | 18 |
| `coder` | Qwen/Qwen2.5-Coder-0.5B-Instruct | 2.14.0 | 384 | 4 | 2.802% | 0 | 7 |
| `q3` | Qwen/Qwen3-0.6B-Base | 2.9.1 | 128 | 18 | 3.728% | 0 | 44 |
| `pythia` | EleutherAI/pythia-410m-deduped | 2.14.0 | 160 | 52 | 24.468% | 0 | 12 |
| `code` | bigcode/tiny_starcoder_py | 2.9.1 | 192 | 3 | 1.564% | 0 | 20 |
| `bloomz` | bigscience/bloomz-560m | 2.14.0 | 256 | 33 | 31.346% | 0 | 18 |
| `smol` | HuggingFaceTB/SmolLM2-360M-Instruct | 2.9.1 | 320 | 12 | 4.730% | 0 | 24 |
| `swallow` | llm-jp/llm-jp-3-150m | 2.14.0 | 384 | 3 | 5.894% | 0 | 7 |
| `small` | HuggingFaceTB/SmolLM-135M-Instruct | 2.9.1 | 128 | 14 | 11.540% | 0 | 35 |
| `q2` | Qwen/Qwen2-0.5B | 2.14.0 | 160 | 6 | 2.156% | 0 | 12 |

In each panel, **6,688 of 6,912** batch appends (96.8%) used one-token replay. The other **224** rebuilt the active prefix. Prefills are excluded. At the end of all 72 free-generation trials, the final logits and every layer's live keys and values matched a fresh forward with caching enabled. The cache comparison covered 447,569,920 BF16 elements. Logit references at each step came from uncached forwards on the actual prefix.

## Additional inputs

| Test | Trials | Exact next-token vectors | Equal final caches |
| --- | ---: | ---: | ---: |
| [Short prefixes and capacity limits](../../evidence/field/bf16-replay/edges.json) | 72 | 2,736 / 2,736 | 72 / 72 |
| [Text prompts on both builds](../../evidence/field/bf16-replay/text.json) | 96 | 3,168 / 3,168 | 96 / 96 |

* **Boundaries.** Independent token IDs, each checkpoint's original build, all three batch sizes and 18 appends. Half the trials start at one token. The other half finish at the last available slot. An earlier implementation had six unequal Pythia-160M score vectors on short batches even though all choices matched. Preserving all rows through the first complete tile fixed that discrepancy.
* **Text.** All twelve checkpoints on each build, using one sequence at a time and a capacity of 160. Four prompts cover an English science question, Python, Japanese and Thai. Each run appends 32 tokens. The same tokenizer inputs were checked across builds. Each run is compared to its own build's original model.
* **Intermediate cache state.** A [separate test](../../evidence/field/bf16-replay/states.json) feeds tokens from the [fixed passage](causal_state.py) one at a time, using three 40-token slices. For each checkpoint and batch size, it compares every layer's live keys and values with a fresh cache at each prefix from 1 through 40. On both builds together, all 2,880 prefixes matched, including 5,760 score vectors and 2,869,186,560 cache elements. Earlier positions count again as the prefix grows. Of 2,808 appends, 2,006 used one-token replay. The first 40 tokens include the initial short projections that need more refreshes.
* **Failure recovery.** [All 36 retries](../../evidence/field/bf16-replay/recovery.json) matched fresh logits and cache contents. On each original checkpoint and build we injected an exception after a refresh, an incremental append and a batch resize wrote their results. Before retrying, we checked the previous cache allocation, its entire contents, input history, schedule and counters.
* **Environment.** Apple M5, macOS 26.6.2, CPU fallback disabled. The [installed wheel](../../evidence/field/bf16-replay/package.json) passed 1,254 tests on PyTorch 2.9.1 and 1,237 on 2.14.0, with 1 and 18 skips respectively. The [regressions](../../tests/test_bf16_replay.py) include recovering from an injected failure after a new batch has already written cache state.

## Try it

This opt-in path handles supported full-attention causal language models on MPS. The model stays in BF16, including its key/value cache. Start with an unpadded batch of equally long sequences. This example uses the pinned SmolLM-135M-Instruct checkpoint in the local directory `weights/small`.

```python
import torch
from transformers import AutoModelForCausalLM
from metalport.graph import capture_decoder

model = AutoModelForCausalLM.from_pretrained(
    "weights/small",
    dtype=torch.bfloat16,
    attn_implementation="sdpa",
    use_safetensors=True,
    local_files_only=True,
).eval().to("mps")

with torch.inference_mode():
    plan = capture_decoder(model, capacity=128, max_batch=3)
    ids = torch.tensor([[20, 41, 37], [72, 30, 84]], device="mps")
    scores = plan.prefill(ids)
    for _ in range(32):
        token = scores.argmax(-1, keepdim=True)
        scores = plan.step(token)
    print(plan.length, plan.incremental, plan.refreshes)
```

Each call returns the next-token scores as `[batch, vocabulary]`. Pass one column of int64 MPS tokens per step. Keep the model and numerical settings fixed and MPS autocast off. Use the same thread and stay inside inference mode. A new prefill replaces the prefix and can change the batch size. The counters accumulate across prompts. The default batch limit is one. [FP32 replay](CAUSAL_REPLAY.md) still handles one sequence.

## Where the drift came from

A full forward can change how it sums a dot product when the number of input rows changes. Even earlier hidden states can round differently. Ordinary caching keeps those old values. Changing the number of queries, the visible key width or the size of a normalization reduction can also change the result. Small differences can accumulate across layers and eventually change the selected token.

The [BF16 pass](../../metalport/bf16_alignment.py) inspects the exported operations. At capture time it uses synthetic inputs with cancelling dot products to reveal changes in accumulation order. It also tests earlier rows for changes in attention and normalization at each prefix length, separately for each batch size. Those probes use FP32 to expose small differences. They never use model predictions or reference prompts.

During [replay](../../metalport/causal_replay.py), very short prefixes keep every real row through the first complete matrix tile. Larger projections use aligned tiles. Attention sees the live keys and uses extra query rows to match the full-prefix shape. At a detected transition the plan rebuilds the prefix to refresh earlier keys and values. Otherwise it appends one token per sequence. The accuracy checks call the original model separately. The plan itself needs no reference model.

**Cost and limits.** Calibrating all lengths and batch sizes takes time. The extra rows, full-width attention work and prefix refreshes can make this slower than ordinary cached decoding. The main quality tests shared the GPU. Use the separate timing runs below for latency comparisons. Calibration samples matrix shapes and cannot prove identical results for every input, device or software version. Test the intended deployment with its own weights and reference. These tests cover greedy choices, logits and cache state. They do not certify attention maps, sampling, padded batches, mixed lengths, sliding windows or general CUDA graph capture.

## Latency on the same token histories

For these two Pythia checkpoints, aligned replay reduced append time by **26–55%** compared with uncached inference. Relative to the old fixed cache, it ranged from **20% faster to 40% slower**. The fixed cache missed choices in all four rows. The aligned and full-prefix paths matched every reference score.

| Checkpoint | Batch | Old choice misses | Old cache (ms) | Aligned (ms) | Full prefix (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pythia 160M | 1 | 5 / 97 | 7.17 | 10.04 | 15.65 |
| Pythia 160M | 3 | 39 / 291 | 11.96 | 9.56 | 18.43 |
| Pythia 410M | 1 | 5 / 97 | 10.69 | 11.14 | 15.10 |
| Pythia 410M | 3 | 8 / 291 | 11.12 | 11.13 | 24.93 |

The [timing runs](../../evidence/field/bf16-replay/timing.json) ran separately on each checkpoint's original build. Each method received identical tokens from the first and third baseline trials, starting with 9 and 31 tokens per sequence respectively. We warmed up all three paths and rotated their order across three measured runs. Each cell is the median of three mean wall times for 96 synchronized batch appends, including any prefix refreshes. Choice counts include prefill. Times exclude export, prefill, input preparation, token selection and correctness checks. Internal cache and mask management is included. Capture and calibration took 6.30 seconds for Pythia 160M and 2.76 seconds for Pythia 410M in these processes. Reusing the plan matters for short prompts.

The [FP32 regression](../../evidence/field/bf16-replay/fp32.json) also passed all 64 original trials. Its 6,208 score vectors matched and the 288 refreshes were unchanged. To repeat it, use the [FP32 benchmark](CAUSAL_REPLAY.md) with the same wheel.

## Reproduce the checks

Use an Apple GPU, an installed MetalPort build and the matching PyTorch and Transformers pair. The original configurations used PyTorch 2.9.1 with Transformers 4.57.3 or PyTorch 2.14.0 with Transformers 5.25.1. Install safetensors and tokenizers as well. Run from the repository root. Use fresh output directories for each run.

Download `config.json`, `model.safetensors` and `tokenizer.json` from the pinned revisions. This helper uses `huggingface_hub` and writes into a directory named by the key in the table.

```python
from huggingface_hub import hf_hub_download
from benchmarks.field.verify_bf16_replay import CONTROL, LOCK

for name in CONTROL:
    spec = LOCK[name]
    for file in ("config.json", "tokenizer.json", "model.safetensors"):
        hf_hub_download(spec["model"], file, revision=spec["revision"],
                        local_dir=f"weights/{name}")
```

Run this block once in each environment, with no other GPU jobs during timing. The baseline saves the old token histories and full reference vectors in temporary safetensors files. Keep them until the paired checks finish. The runner verifies weight hashes, reproduces the historical worst error and choice count, then checks the trace hashes before replay.

```bash
set -eu
export PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1
version=$(python -c 'import torch; print(torch.__version__.split("+")[0])')
case "$version" in
    2.9.1) names="neo med q3 code smol small" ;;
    2.14.0) names="gpt coder pythia bloomz swallow q2" ;;
    *) exit 1 ;;
esac
out="bf16-runs/$version"
mkdir -p "$out"
for name in $names; do
    python -m benchmarks.field.bf16_replay weights "$out/traces" "$name" baseline
    for mode in check edges recovery; do
        python -m benchmarks.field.bf16_replay weights "$out/traces" "$name" "$mode" \
            --output "$out/$mode-$name.json"
    done
    case "$name" in
        neo|pythia)
            python -m benchmarks.field.bf16_replay weights "$out/traces" "$name" timing \
                --output "$out/timing-$name.json" ;;
    esac
done
for name in neo med q3 code smol small gpt coder pythia bloomz swallow q2; do
    for mode in text states; do
        python -m benchmarks.field.bf16_replay weights "$out/traces" "$name" "$mode" \
            --output "$out/$mode-$name.json"
    done
done
```

The [runner](bf16_replay.py) applies the original quality threshold and checks final cache equality for free generation. The [offline verifier](verify_bf16_replay.py) checks the stronger exact results in the committed reports. Run `python -S -m benchmarks.field.verify_bf16_replay` without model downloads or a GPU. This checks internal consistency, hashes, coverage and the historical comparison. Recomputing logits requires the model runs above.
