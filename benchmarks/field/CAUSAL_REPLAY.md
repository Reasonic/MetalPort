# Keeping cached decoder scores close to full-prefix inference

For padded prompts or requests of different lengths, use the separate [mixed-length decoder](MIXED_REPLAY.md#try-mixed-lengths). The measurements here cover the original path.

[Checklist](../../CHECKLIST.md) · [Batched BF16 replay](BF16_REPLAY.md) · [Original drift measurements](ATOMIC_REPLAY.md#full-prefix-replay-and-cache-drift) · [Benchmark](causal_replay.py) · [Offline verifier](verify_causal_replay.py)

Use `metalport.graph.capture_decoder` when matching the logits of an unmodified FP32 language model on MPS matters more than the lowest per-token latency. The decoder owns its key/value cache and token history. It exports one graph to process a prompt and another to append a token. It can rebuild a prefix when a change in the number of rows affects earlier calculations.

## What changed on the M5

On the [original eight prompts](../../evidence/field/causal-replay/main.json), ordinary incremental decoding passed **23 of 64** runs. The aligned decoder passed **64 of 64**. A run covers one prompt, model, PyTorch build and attention backend. Each run checks the prompt and 96 autoregressive steps against the original model with caching disabled. Both methods picked the same top token at every position. The improvement is in the rest of the vocabulary scores.

| Model | Ordinary cache passes | Aligned passes | Worst ordinary relative L2 error | Worst aligned relative L2 error | Incremental steps | Prefix rebuilds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Pythia 410M deduped | 0/32 | 32/32 | 0.02578% | 0 | 2,940 | 132 |
| DistilGPT2 | 23/32 | 32/32 | 0.00866% | 0 | 2,916 | 156 |

The acceptance limit stayed at **0.005%**. The ordinary cache had zero measured error on the 64 prefills alone. The aligned path had zero measured error on **6,208/6,208** positions. It used one-token replay for **5,856 of 6,144** appends (95.3%). It recomputed the prefix on 288 appends (4.7%).

The [256-step check](../../evidence/field/causal-replay/long.json) extends the first two prompts on the same two models, attention backends and builds. All **16/16** runs passed. The scores had zero measured error across **4,112 positions**, with 3,996 incremental appends and 100 prefix rebuilds. These prompts overlap the main test.

### Four additional prompts

The [second prompt set](../../evidence/field/causal-replay/held.json) covered an English note, a technical question, a translation request in Thai and Python code completion. These prompts exposed the short-prefix issue described below during development. The table reports their rerun on the final package. Treat them as regression coverage. They are no longer a blind test.

| Checkpoint | Runs within tolerance | Positions with zero measured error | Incremental appends | Rebuilds |
| --- | ---: | ---: | ---: | ---: |
| Pythia 410M deduped | 16/16 | 1,552 | 1,486 | 50 |
| DistilGPT2 | 16/16 | 1,552 | 1,485 | 51 |
| Pythia 160M deduped | 16/16 | 1,552 | 1,482 | 54 |
| SmolLM 135M Instruct | 16/16 | 1,552 | 1,508 | 28 |
| SmolLM2 360M Instruct | 16/16 | 1,552 | 1,483 | 53 |
| Qwen2.5-Coder 0.5B Instruct | 16/16 | 1,552 | 1,456 | 80 |
| BLOOMZ 560M | 8/8 | 776 | 734 | 34 |
| **Total** | **104/104** | **10,088** | **9,634** | **350** |

BLOOMZ uses eager attention by default, so it ran once per prompt and build. Each other checkpoint ran with native SDPA and eager attention. All seven models used the same alignment pass. Timing data from the quality tests includes concurrent work on the M5 and is unsuitable for comparing speed.

### Inspecting the stored cache directly

The [state test](causal_state.py) feeds a fixed text one token at a time. This takes the model through prefixes it might never choose in greedy generation. For every length from 1 to 161 it also gives the unmodified model the entire prefix and requests a fresh cache. The test copies both sets of scores and the entire live cache to CPU and checks finite FP32 values and equality with `torch.equal`. It includes every layer and every earlier position.

[All 2,254 prefixes](../../evidence/field/causal-replay/state.json) matched on scores, top token, keys and values. This covers seven checkpoints on two builds, using their default attention implementations. There were 2,123 one-token updates, 117 rebuilds and 14 initial tokens. The cache comparisons cover 4,279,951,872 values, counting earlier positions again at each prefix. These are direct equality checks with a fresh cache. The separate generation benchmark measures error against a model running without a cache.

## What the accuracy costs

In the [separate timing run](../../evidence/field/causal-replay/latency.json), ordinary caching was fastest on these short prompts. The aligned decoder took **19–96% longer per append** than that cache. It reduced append time by **11–35%** compared with a full forward at every step. Use it when the vocabulary scores matter enough to justify the extra work.

| Model | PyTorch | Ordinary cache (ms) | Aligned (ms) | Full prefix (ms) | Capture once (s) |
| --- | --- | ---: | ---: | ---: | ---: |
| Pythia 410M | 2.9.1 | 14.93 | 21.93 | 33.82 | 5.83 |
| Pythia 410M | 2.14.0 | 16.42 | 19.50 | 28.03 | 3.18 |
| DistilGPT2 | 2.9.1 | 4.12 | 7.53 | 10.70 | 6.60 |
| DistilGPT2 | 2.14.0 | 3.46 | 6.78 | 7.62 | 2.09 |

We ran one benchmark process at a time on this M5 using native SDPA. We rotated call order and synchronized MPS before and after each forward. After discarding the first prompt as warm-up, each value is the mean of 192 appends on two prompts, including any rebuilds. Token selection, input preparation outside the measured call, prompt prefill and capture are excluded. These are small samples. The original cache uses eager PyTorch while the aligned path also pays the cost of graph replay and rollback protection. This comparison does not isolate the cost of any single operation.

To repeat the timing sample, run the main command with `--impl auto --baseline --prompts 3`, one model per process. Use a fresh output filename each time. Repeat for both builds.

## Try it

Use a supported Transformers causal language model in evaluation mode with FP32 parameters on MPS. This example needs the DistilGPT2 checkpoint in the local benchmark directory. Adjust the path for your local files. We tested PyTorch 2.9.1 with Transformers 4.57.3 and PyTorch 2.14.0 with Transformers 5.25.1.

```python
import torch
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM
from metalport.graph import capture_decoder

path = ".cache/replay/gpt"
tokenizer = Tokenizer.from_file(f"{path}/tokenizer.json")
model = AutoModelForCausalLM.from_pretrained(
    path, dtype=torch.float32, local_files_only=True, use_safetensors=True
).eval().to("mps")

with torch.inference_mode():
    plan = capture_decoder(model, capacity=128)
    prompt = tokenizer.encode("Once upon a time in a small town").ids
    logits = plan.prefill(torch.tensor([prompt], device="mps"))
    generated = []
    for _ in range(24):
        token = logits.argmax(dim=-1, keepdim=True)
        generated.append(token.item())
        logits = plan.step(token)
    print(tokenizer.decode(generated))
    print(plan.incremental, plan.refreshes)
```

* Pass an unpadded int64 MPS tensor of shape `[1, n]` to `prefill` and `[1, 1]` to `step`. Each returns next-token logits of shape `[1, vocab]`. Calling `prefill` again replaces the current sequence. The two counters accumulate across prompts.
* Size the capacity to cover the prompt and all appended tokens. An append beyond capacity raises `Unsupported`. Reuse the plan across prompts to amortize export and calibration.
* Keep weights, configuration, numerical settings and device fixed. Run on the capture thread under `torch.inference_mode()`, with autocast off. Use a separate plan for each independent sequence.
* The initial scope is uniform full self-attention with standard eager or native SDPA, including grouped key/value heads and a broadcast key bias. The model needs to support the Transformers static cache and PyTorch export. Mixed attention, sliding windows, padded batches, sampling logic, training and distributed inference are outside the tested scope. Existing graph and cache defaults are unchanged.

## What caused the drift

A causal mask keeps future tokens from contributing mathematically. It does not fix the summation order of a floating-point reduction. On this M5, the same input row produced a different projection when evaluated alone and as the last row of a larger matrix. Even when the new row was corrected, old keys and values could have been generated with a different reduction order. The [first-step control](prefix_drift.py) showed the effect on real inputs.

The [alignment pass](../../metalport/graph_alignment.py) probes the device during capture. It compares projections on repeated rows, checks whether appending a causally masked position alters earlier attention outputs and checks normalization reductions on independent rows. These probes use a private generator. Neither the model name nor the prompt selects a schedule.

1. The decode graph pads a projection to the first measured equivalent row count. For attention, it tries a 32-row calculation only if that at least halves the query rows and every tested row agrees with the corresponding full result. Otherwise it uses the full query width. It discards all dummy outputs.
2. At lengths where prior rows can change, the [decoder](../../metalport/causal_replay.py) rebuilds the active prefix from the stored token IDs. Other steps consume one token. Only the benchmark computes independent reference logits on every step.
3. The [journal](../../metalport/graph_state.py) reuses an immutable index span within one replay. Each destination checks its own live upper bound. A symbolic prefix beginning at zero preserves the selected row coordinates. Consecutive writes to those same rows share a rollback snapshot across layers. A slice relative to the end of a live prefix retains the conservative view snapshot.
4. The token history advances only after synchronized replay succeeds. [Failure tests](../../tests/test_causal_replay.py) inject exceptions after cache writes. [Span tests](../../tests/test_dynamic_spans.py) cover shorter destinations, mutated indices, nested slices and lengths on both sides of the 64-index guard threshold.

The probes sample numerical behavior. They cannot prove it for every input, kernel, OS version or accelerator. For a new model, compare the result with the original model on representative sequences before relying on it. Wider matrix operations, attention scratch buffers and occasional complete prefix refreshes have real costs. Capture time and temporary storage increase with the configured context capacity.

## Why the shorter tests matter

SmolLM initially started to differ at the 80th token. A scan with independent input rows found reduction changes at lengths 80 and 160 on PyTorch 2.9.1. The same lengths did not apply on 2.14. The pass now probes the mean reduction used by RMS normalization on the local build.

A separate SmolLM run on the new English prompts revealed that a smaller attention tile could pass a sample at length 33 but differ on real inputs. Errors remained below the quality limit and persisted through position 63. Disabling the shortcut removed all 31 differences in a controlled replay. Requiring at least a twofold reduction in rows also removed all 31. The decoder keeps the full width for short prefixes.

## Measurement protocol

The same [installed package](../../evidence/field/causal-replay/package.json) ran on both PyTorch builds. Its 230 runtime files matched the working tree. On 2.9.1 the full suite passed 1,251 tests with one skip. On 2.14.0 it passed 1,234 tests with 18 skips. The two suites overlap.

The [runner](causal_replay.py) compares against the unchanged model using `use_cache=False` on the entire sequence at each step. The aligned decoder drives greedy generation. Every score vector must be finite, the chosen token must agree at every position, and the worst relative L2 logit error over the sequence must be below **0.00005**. The generation reports count a position as `exact` when its measured FP32 relative L2 error is zero over the entire vocabulary. This measures more than a matching top choice. It does not establish bitwise identity. Each prompt includes a prefill comparison.

The ordinary cached control uses the original live-width static cache. The verifier compares its maximum errors, exact counts and token digests with the original [automatic](../../evidence/field/atomic-replay/prefix-96.json) and [eager](../../evidence/field/atomic-replay/prefix-96-eager.json) reports. The same eight prompts run under both attention backends and both builds. Runs on additional prompts and at longer context lengths are kept separate.

## The earlier batch discrepancies

The [older sweep](CONTINUITY.md#what-went-wrong-with-full-fusion) had **16 configurations** that differed from full-prefix inference. Four used FP32. The other 12 used BF16 and subsequently passed the [batched BF16 replay tests](BF16_REPLAY.md). A configuration can contain several trials with different batch sizes.

The [seeded control](causal_batches.py) reproduced the original worst FP32 error for each of the four configurations, including the original attention settings, inputs and cache capacities. The ordinary cache drove these histories. We then took the same prefixes and ran each sequence separately against two references, the full original batch and the same example alone without a cache.

The [single-sequence decoder](../../evidence/field/causal-replay/batches.json) matched **852/852** full vocabulary vectors by direct element comparison against the single-example reference, including all 24 trials. Against the original batch, **22/24** trials passed. The two misses also occurred when the model recomputed each sequence independently without any cache. This isolates a second source of drift in the matrix dimensions used for different batch sizes.

The [batch-shape experiment](batch_alignment.py) uses the product of batch size and context length to select projection and normalization sizes. It still processes the sequences serially. In the [paired rerun](../../evidence/field/causal-replay/grouped.json), **24/24** trials passed against both references. The table gives the worst relative L2 error against full-prefix inference on the original batch. Each row includes batch sizes one, two and three.

| Checkpoint | PyTorch | Seed | Original cache | Independent aligned rows | Preserve batch dimensions |
| --- | --- | ---: | ---: | ---: | ---: |
| Pythia 160M | 2.9.1 | 82158 | 0.06513% | 0.00163% | 0.00235% |
| SmolLM 135M | 2.9.1 | 82168 | 0.00810% | 0.00056% | 0.00048% |
| Pythia 160M | 2.9.1 | 82230 | 0.03474% | 0.00114% | 0.00114% |
| Pythia 410M | 2.14.0 | 82235 | 0.00519% | 0.00565% | 0.00398% |

The batch experiment kept **852/852** greedy choices, with 734 incremental appends and 74 rebuilds. It gives up some of the agreement with single-row inference. Only 535 of 852 score vectors remained exactly equal to that separate reference. The benchmark measures the next-token scores. It does not certify intermediate attention maps, a parallel batch implementation or a general fix for BF16. The public single-sequence path keeps its own calibration.

### Matching the original batch more closely

A [second experiment](../../evidence/field/causal-replay/expanded.json) also reproduced the batch dimension in eager attention products, softmax and linear projections. Replicating the operations alone initially missed the limit on Pythia 410M with three examples. Probing masked appends with that actual batch dimension revealed an additional change in rounding at prefix length 32. Refreshing when these probes detect a change reduced measured error against the original batch to **zero in all 24 trials**, covering 852 next-token comparisons. The probe derives the lengths from the operations on the device.

This used 718 incremental appends and 90 prefix rebuilds. An incremental step still does substantial work on dummy rows. Against an independently recomputed single row, only 458/852 vectors were exactly equal and 22/24 trials met the limit. The two references themselves differ beyond tolerance on two trials. Select the reference that matches the actual application. Both batch experiments remain outside the public API.

## Reproduce

The runner expects the pinned checkpoints in subdirectories named by [transfer-lock.json](transfer-lock.json) and [decode-lock.json](decode-lock.json). It verifies local weights before loading them and runs without implicit CPU fallback. Use a fresh output directory for each build.

```bash
export PYTORCH_ENABLE_MPS_FALLBACK=0
root=.cache/replay
out=$(mktemp -d)
for impl in auto eager; do
    python -m benchmarks.field.causal_replay "$root" "$out/matched-$impl.json" \
        pythia gpt --impl "$impl" --baseline
    python -m benchmarks.field.causal_replay "$root" "$out/long-$impl.json" \
        pythia gpt --impl "$impl" --steps 256 --capacity 288 --prompts 2
    python -m benchmarks.field.causal_replay "$root" "$out/held-$impl.json" \
        pythia gpt small smol neo coder --impl "$impl" --held-out --capacity 208
done
python -m benchmarks.field.causal_replay "$root" "$out/held-bloomz.json" \
    bloomz --held-out --capacity 208
```

For the direct state check, run each checkpoint on both builds. Use the original PyTorch version for each historical seed.

```bash
for model in pythia gpt neo small smol coder bloomz; do
    python -m benchmarks.field.causal_state "$root" "$out/state-$model.json" "$model"
done
# PyTorch 2.9.1
seeds="82158 82168 82230"
# Use seeds="82235" on PyTorch 2.14.0
for seed in $seeds; do
    python -m benchmarks.field.causal_batches "$root" "$out/separate-$seed.json" "$seed" || {
        test "$seed" = 82235 && test -s "$out/separate-$seed.json" || exit 1
    }
    python -m benchmarks.field.causal_batches "$root" "$out/grouped-$seed.json" "$seed" --preserve-batch
    python -m benchmarks.field.causal_batches "$root" "$out/expanded-$seed.json" "$seed" --preserve-batch --expand-attention
done
```

The separate comparison for seed 82235 writes its report and exits with a failure because two batch comparisons exceed the limit.

The archive runs each checkpoint in its own process. The equivalent grouped commands above reduce startup overhead. To audit saved measurements without PyTorch, a GPU or the weights, run `python -m benchmarks.field.verify_causal_replay` from the repository root. This checks report consistency and the prior baseline. It cannot reconstruct the tensors without executing the models.
