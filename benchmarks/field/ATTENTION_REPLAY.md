# Long attention gradients and cached decoding on M5

[Checklist](../../CHECKLIST.md) · [Summaries and input hashes](../../evidence/field/attention-replay) · [Projection and cache layouts](CACHE_LAYOUTS.md)

**65,536 streaming derivative checks passed.** A separate test of new Gaussian score functions exposed eight differences with the CPU implementation at nearly tied maxima. The default decoder matched every cached step on six checkpoints. These are correctness results. The tests ran concurrently with other GPU jobs, so their timings are unsuitable for performance comparisons.

We used one Apple M5 with 32 GB of memory, macOS 26.6.2, PyTorch 2.9.1 and 2.14.0, and disabled implicit CPU fallback. Counts include both builds running the same seeds. The [gradient harness](gradients.py) checks output, log-sum-exp, maximum scores, first derivatives and Hessian-vector products against independent CPU computations. A Hessian-vector product tests how the gradient changes in a chosen direction. The harness tests floating-point results by dtype, including a small absolute-error allowance near zero.

Run `python -m benchmarks.field.verify_attention_replay` to recount the gradient and fixed-width decoding summaries. The [unit suite](../../evidence/field/attention-replay/suite.json) ran the same 1,221 tests against the checkout and the installed wheel on each PyTorch version. All four runs finished without failures. PyTorch 2.9.1 skipped one native stream pool test per run. PyTorch 2.14.0 skipped 18 per run, including ten requiring Transformers 4.57, six requiring the FastWan environment and two requiring video dependencies. The numerical experiments below are separate from this suite.

## Long reductions

The [streaming backward shader](../../metalport/attention_second.metal) carries forward rounding residuals when accumulating over at least 2,048 keys. At 32,767 keys the [regression case](../../tests/test_attention_second.py) reduced relative error in the query Hessian-vector product from 6.87 × 10⁻⁵ to 2.08 × 10⁻⁵. The FP32 limit remains 5 × 10⁻⁵. Scores still stream through the shader without storing a full attention matrix.

| Panel | First seed | Keys | Passed across two builds |
| --- | ---: | ---: | ---: |
| Extended score functions, decoding | 14602000 | 4,096–32,767 | 16,384 |
| Default score set, decoding | 16740100 | 4,096–32,767 | 16,384 |
| Activation functions, decoding | 16800300 | 4,096–32,767 | 16,384 |
| Extended score functions, larger query batches | 16938000 | 511–4,099 | 16,384 |

[Streaming results](../../evidence/field/attention-replay/streaming.json) include counts by dtype and function, seeds, runtime hashes and SHA-256 digests of the individual trial logs. The CPU reference accumulates dot products in double precision, applies scale and bias, and rounds once to FP32. The trigonometric control also evaluates sine and cosine in double precision.

## Gaussian score functions

The [score compiler](../../metalport/compiler/score_unary.py) handles the default GELU formula, erf and erfc. It evaluates the positive erfc tail directly to preserve small values. On a grid of 1,800,001 FP32 inputs between −9 and 9, maximum absolute errors against a double-precision reference were 1.42 × 10⁻⁷ for erf and 1.66 × 10⁻⁷ for erfc. The [regressions](../../tests/test_gaussian_attention.py) cover both derivatives, small tails and dynamic inference.

| Reference for the score function | Standard shapes | Large shapes | Long decoding | Total |
| --- | ---: | ---: | ---: | ---: |
| [Ordinary CPU FP32](../../evidence/field/attention-replay/gaussian.json) | 2,040/2,048 | 1,024/1,024 | 1,024/1,024 | **4,088/4,096** |
| [Double evaluation rounded to FP32](../../evidence/field/attention-replay/gaussian-double.json) | 2,048/2,048 | 1,024/1,024 | 1,024/1,024 | 4,096/4,096 |

The same four erf cases failed on each build. The largest score change affecting a maximum was 2⁻²⁴. That changed which keys shared the maximum in seven rows per build. A [diagnostic](peak_control.py) using the observed maximum masks isolated the bias-gradient differences. The double-precision reference is a separate control. Both diagnostics leave the eight original failures on record.

## Cached decoding

With eight prompts per checkpoint and 256 generated steps plus prefill, automatic replay preserved **24,672/24,672** choices and matched both logits and key/value buffers bit for bit. The [six checkpoints](../../evidence/field/attention-replay/decode.json) were Pythia 160M and 410M deduped, SmolLM 135M Instruct, SmolLM2 360M Instruct, Qwen2.5 Coder 0.5B Instruct and DistilGPT2. Each run used a 384-position FP32 cache, journaled writes, the same inputs as its eager reference, and three invalid-input probes per checkpoint. Each step advances with the reference token.

| Strategy | Exact cached steps | Checkpoint/build pairs within the numerical limit |
| --- | ---: | ---: |
| Automatic, keeping native SDPA | 24,672 | 12/12 |
| Forced attention fusion | 0 | 10/12 |
| Experimental compensated shader | 0 | 10/12 |
| Experimental split matmul, softmax and matmul | 12,336 | 11/12 |

All four strategies picked the same tokens on these prompts. Pythia 410M exceeded the 5 × 10⁻⁵ relative error limit under forced fusion on both builds. Splitting the operation matched native PyTorch 2.9.1 exactly but missed the limit on 2.14.0. The experimental variants were local diagnostics. Neither is enabled. [Earlier prompts](COMPACT.md#pythia) also produced different token choices under forced fusion.

## Growing cache on the installed wheel

The [installed package checks](../../evidence/field/attention-replay/prefix.json) cover the same six decoders plus BLOOMZ-560M. PyTorch 2.9.1 used Transformers 4.57.3. PyTorch 2.14.0 used Transformers 5.25.1. Both imported the same MetalPort runtime as the final [ordered launch checks](ARCHITECTURES.md). We used the model revisions in [transfer-lock.json](transfer-lock.json) and [decode-lock.json](decode-lock.json).

Forcing SDPA failed to load BLOOMZ on the first build. The benchmark now accepts `--impl auto`, which leaves backend selection to Transformers and records the actual implementation. BLOOMZ used eager attention and the compiled score operations. The other six used native SDPA. This choice is separate from `--auto`, which configures MetalPort's replay strategy.

The first two simultaneous 512-step live runs used a new key length at every step. We stopped them when system swap use reached about 42 GB. The replacement runs used one long decoder process at a time and `--key-bucket 64`. The benchmark rounds the width of a decode read up to the next bucket, clips it to capacity and masks every position beyond the live prefix. Prefill retains the prompt length. The caller still owns a fixed cache allocation.

- **57,456/57,456** replay steps matched eager logits, token choices and cache state exactly. Each build ran seven checkpoints, eight prompts per checkpoint, prefill and 512 steps. Each model used nine decode widths from 64 through 576 in a cache with capacity 640.
- The largest sampled Metal driver allocation in a decoder process was 5.65 GB, rounded up. The runner samples every 32 steps and at the end of each prompt. System swap and sampled driver allocations measure different resources. Concurrency also changed, so these observations cannot establish a memory reduction factor.
- In the independent **32-step check**, each model ran with a bucket size of 1 and 64. The unwrapped model also recomputed each prefix without a cache. All 7,392 choices agreed across replay, eager cached and uncached execution. The maximum relative logit errors against uncached evaluation were identical between the two widths for all 112 paired prompts. Both cached paths shared the six failures below.
- The long and short panels also rejected 126 bad inputs with the cache unchanged. The benchmark first tests equal, finite caches and computes relative errors on any mismatch. Repeating all 28 short configurations before and after this validation optimization produced identical per-prompt measurements. The 2.14 long run retained the completed BLOOMZ measurement and restarted the remaining models with the faster check.

| Checkpoint | PyTorch | Worst relative error against uncached evaluation | Configurations exceeding 5 × 10⁻⁵ |
| --- | --- | ---: | ---: |
| Pythia 410M | 2.9.1 | 8.674 × 10⁻⁵ | 2 |
| Pythia 410M | 2.14.0 | 8.440 × 10⁻⁵ | 2 |
| DistilGPT2 | 2.14.0 | 6.836 × 10⁻⁵ | 2 |

The other 22 configurations passed both the token and numerical checks. Equal results with the same cache shape do not imply equality to a forward pass that recomputes the entire sequence.

### Why the uncached failures stay open

The [additional controls](../../evidence/field/attention-replay/controls.json) repeated Pythia 410M and DistilGPT2 on the same eight prompts. Every cached replay still matched the eager cached logits and state exactly. Every token choice also agreed with the uncached model.

| Additional check | Matching choices | Configurations within the uncached logit limit |
| --- | ---: | ---: |
| Eager attention, 32 steps, automatic and ordered replay | 4,224/4,224 | 4/16 |
| Model-selected attention, 64 steps, automatic replay | 4,160/4,160 | 2/8 |

Only DistilGPT2 on 2.9.1 stayed within tolerance in these controls. For each prompt the maximum error was the same with either bucket width. With eager attention, disabling fusion through ordered replay also left the errors unchanged. Pythia on 2.14.0 had the largest relative error, 1.3654 × 10⁻⁴ at 64 steps. The differences are already present in eager cached evaluation. These checks cannot identify which operation first diverges from the uncached model.

### Variable batch sizes

The [batched runs](../../evidence/field/attention-replay/batched.json) used seeded random token IDs on six of the seven models, omitting Pythia 160M. Each model decoded 16 steps with batches of 1, 2, 3, 1 and 2. The cache read widths grew from 13 to 26 to 39 and then stopped at the 47-position capacity. Across both builds, all **1,020** replay steps matched cached logits and state exactly. All **1,836** token choices agreed and all **36** bad inputs left the cache unchanged. This panel has no uncached comparison.

### Reproduce the cache checks

Run `python -m benchmarks.field.verify_prefix` for the offline count and the list of missed limits. The saved data omits the per-step timing arrays. To repeat the growing-cache checks with all seven pinned model directories under `.cache/replay`, use Bash and a fresh output directory on each build. The oracle commands record all models before reporting a nonzero exit status on a failed tolerance.

```bash
export PYTORCH_ENABLE_MPS_FALLBACK=0
models=(bloomz pythia small coder smol gpt neo)
options=(--impl auto --auto --live --journal --prompts --seed 30231057)
python -m benchmarks.field.cache_decode long.json "${models[@]}" "${options[@]}" \
  --steps 512 --capacity 640 --key-bucket 64
for width in 64 1; do
  python -m benchmarks.field.cache_decode "uncached-$width.json" "${models[@]}" "${options[@]}" \
    --steps 32 --capacity 128 --key-bucket "$width" --oracle
done
```

The variable-batch check uses generated inputs. Run `python -m benchmarks.field.verify_prefix --batched` to audit it offline.

```bash
python -m benchmarks.field.cache_decode batched.json pythia gpt bloomz smol small coder \
  --impl auto --auto --live --journal --steps 16 --trials 5 --seed 37034057 \
  --capacity 47 --key-bucket 13
```

For the additional controls, use the same environment and inspect the nonzero oracle results after each command. Run `python -m benchmarks.field.verify_prefix --controls` to audit the archived measurements.

```bash
probe=(pythia gpt --live --journal --prompts --seed 30231057 --capacity 128 --oracle)
for width in 64 1; do
  for mode in auto ordered; do
    python -m benchmarks.field.cache_decode "eager-$mode-$width.json" "${probe[@]}" \
      --impl eager "--$mode" --steps 32 --key-bucket "$width"
  done
  python -m benchmarks.field.cache_decode "extended-$width.json" "${probe[@]}" \
    --impl auto --auto --steps 64 --key-bucket "$width"
done
```

## Reproduce the gradient checks

Use a different output directory for each PyTorch build. Run from a checkout with the [field dependencies and pinned model files](DECODE.md). The original FP32 Gaussian panel exits with an error after recording its four failures on each build.

```bash
export PYTORCH_ENABLE_MPS_FALLBACK=0
out=attention-results
mkdir -p "$out"
grad=(python -m benchmarks.field.gradients)
base=(--second --peak --precise-scores)
"${grad[@]}" "$out/extended.jsonl" "${base[@]}" --precise-trig --extended --decode --count 8192 --seed 14602000
"${grad[@]}" "$out/dense.jsonl" "${base[@]}" --precise-trig --decode --count 8192 --seed 16740100
"${grad[@]}" "$out/activations.jsonl" "${base[@]}" --precise-trig --activations --decode --count 8192 --seed 16800300
"${grad[@]}" "$out/large.jsonl" "${base[@]}" --precise-trig --large --extended --count 8192 --seed 16938000
for mode in fp32 double; do
  extra=()
  if [ "$mode" = double ]; then extra=(--precise-gaussian); fi
  "${grad[@]}" "$out/$mode-large.jsonl" "${base[@]}" --gaussian "${extra[@]}" --large --count 512 --seed 28702000
  "${grad[@]}" "$out/$mode-decode.jsonl" "${base[@]}" --gaussian "${extra[@]}" --decode --count 512 --seed 28803000
  "${grad[@]}" "$out/$mode-regular.jsonl" "${base[@]}" --gaussian "${extra[@]}" --count 1024 --seed 28601000
done
python -m benchmarks.field.peak_control "$out/diagnostic.json" "$out/fp32-regular.jsonl"
python -m benchmarks.field.cache_decode "$out/cache.json" pythia small coder smol gpt neo \
  --impl sdpa --auto --journal --prompts --capacity 384 --steps 256 --seed 20192043
```
