# Qwen4 on a base M5 with 32 GB

[Local evidence](../evidence/engine/inferrax-m5.json) · [Reproduce the short tests](../benchmarks/comparison/INFERENCE.md) · [Inferrax dense projections](INFERRAX_DENSE.md) · [Splash dense projections](SPLASH_DENSE.md)

**The result depends on the request.** On repeated short prompts, Inferrax at 12 GiB produced 56–57 tokens/s. Its 8 GiB default produced 27–31. MetalPort direct produced 32–34 and finished all six changing prompts sooner than default Inferrax. MetalPort and Inferrax used different weight formats. The strongest transferable finding is the impact of retaining frequently selected experts across requests.

**Next experiment for MetalPort.** Measure how much expert data the existing backend rereads before allocating any extra memory. Test retaining hot packed weights within a budget that shrinks as prompt length and KV usage grow. Measure fresh, repeated and alternating prompts across multiple MoE models. For dense layers, test [independent SIMD groups](SPLASH_DENSE.md) separately. Require matching outputs before changing defaults.

## What was measured

One MacBook with a 10-core M5 GPU, 32 GB unified memory, macOS 26.6.2 and models on an external SSD. These are exploratory measurements under desktop use. They are unsuitable for release speedup claims. The [published Inferrax results](https://github.com/erfanzar/inferrax/blob/73e865941808c9824c820388ad6aa9ae50ac0fb4/BENCHMARKS.md#L28-L44) used an M5 Max.

- **MetalPort** used the packed b13044 backend with UD-IQ4_XS GGUF weights. Direct generation is the control. The separate MTP run uses Qwen4's native three-position predictor with verification and replay.
- **Inferrax** used [73e8659](https://github.com/erfanzar/inferrax/tree/73e865941808c9824c820388ad6aa9ae50ac0fb4), built in release mode with the lockfile. One sequence, 65,536 context, 24,576 token budget, FP16 KV, 2 GiB shared cache, no lookahead or draft. Tested the [32 GB default](https://github.com/erfanzar/inferrax/blob/73e865941808c9824c820388ad6aa9ae50ac0fb4/src/server.rs) of 8 GiB expert cache and a manual 16 GiB setting. This OS supports Metal 4.0. We did not trace individual shader selections.
- **MLX** used MLX 0.32.5, mlx-lm 0.32.3.dev12+g4cfc64784 and mlx-vlm 0.8.3. The [driver](../benchmarks/comparison/mlx_ids.py) uses a fresh cache, 1,024-token prompt chunks and final-position logits. Like the [upstream comparison](https://github.com/erfanzar/inferrax/blob/73e865941808c9824c820388ad6aa9ae50ac0fb4/benchmarks/compare.py), it registers the affine 4-bit layout in the existing PLE reader and accesses the embedding tables externally. No weight conversion.
- **Weights.** Inferrax and MLX share the [public LM Studio affine 4-bit checkpoint](https://huggingface.co/lmstudio-community/Qwen4-35B-A3B-MLX-4bit/tree/6a3a6ed7b4200b658fb10b690d869272e93cb598). All seven shard SHA-256 digests verified. Inferrax inspected the earlier ten-shard mixed-bit pack but failed during inference with `missing tensor language_model.model.layers.1.ple.ple_embedding.layer_multipliers`. The named tensor is absent. This failure alone says nothing about six-bit kernel support. Comparisons to MetalPort include the different quantization.
- **Timing.** The engines received the same token IDs directly. Each request starts with a fresh prompt cache. TTFT measures time to the first token inside the runtime. It excludes startup, tokenization, HTTP and UI work. Input rate divides input length by TTFT, so includes the first decode and scheduling overhead. Output rate divides the remaining token count by elapsed time after the first token. All throughput cases require exactly 128 outputs for the short prompts and 192 for the long prompts.
- **Load.** Runs were serialized, interrupted for renders or resource pressure and resumed from completed requests. A restart repeats the warmup. Other CPU and desktop activity varied, including background SSD download activity in the first MetalPort pass. Later controls ran at low CPU priority. These runs did not alternate engines in pairs. The RSS fields are cumulative samples of process groups, not comparable physical memory measurements. The expert read counters track logical loads and cannot measure SSD traffic.

## Changing prompts

One completed request per cell after a disjoint warmup. Requests may inherit resident weights. No answer or prompt prefix was reused. Time in seconds, rates in tokens/s.

| Input | MetalPort first | Inferrax 8 GiB first | MetalPort input rate | Inferrax input rate | MetalPort output rate | Inferrax output rate | MetalPort total | Inferrax total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Coding 41 | 0.25 | 1.81 | 162 | 23 | 34.5 | 18.6 | 3.93 | 8.64 |
| Chat 54 | 0.25 | 1.66 | 215 | 33 | 34.5 | 23.1 | 3.94 | 7.15 |
| Code 4,096 | 5.32 | 15.24 | 770 | 269 | 33.6 | 17.8 | 11.01 | 25.99 |
| Tickets 4,096 | 4.76 | 10.93 | 861 | 375 | 32.4 | 14.8 | 10.65 | 23.81 |
| Orders 16,384 | 20.43 | 41.47 | 802 | 395 | 31.6 | 16.1 | 26.48 | 53.32 |
| Code 32,768 | 42.41 | 107.23 | 773 | 306 | 31.4 | 14.9 | 48.49 | 120.09 |

## Repeating the same request

Each entry is the median of five measured requests after one full warmup per prompt. A restart requires another full warmup. Every request recomputes the entire prompt. Coding is 41 input tokens and chat is 54, both with exactly 128 output tokens. No speculative decoding in this table.

| Runtime | Coding TTFT | Coding tokens/s | Coding total | Chat TTFT | Chat tokens/s | Chat total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MetalPort direct | 252 ms | 32.1 | 4.21 s | 250 ms | 33.5 | 4.04 s |
| Inferrax 8 GiB | 780 ms | 26.6 | 5.56 s | 902 ms | 31.0 | 5.00 s |
| Inferrax 12 GiB | 244 ms | 56.9 | 2.48 s | 308 ms | 55.8 | 2.58 s |
| Inferrax 16 GiB | 268 ms | 55.0 | 2.58 s | 346 ms | 52.0 | 2.78 s |
| MLX with 8 GiB expert offload | 1,254 ms | 7.1 | 19.04 s | 1,159 ms | 9.2 | 14.99 s |

The 8 GiB Inferrax cache reloaded a median 4.28 GiB of expert data for coding and 1.63 GiB for chat per request. With either larger limit, median logical reads fell to zero. The resident experts after coding occupied 10.82 GiB in the larger caches. Prompt reuse cannot explain the improvement. The difference between the two larger limits is too small for a firm ranking given changing conditions.

All 30 measured Inferrax short replies matched their respective prompt's original greedy token sequence. With identical weights and the same 8 GiB expert budget, MLX and Inferrax shared only the first 19 tokens on coding and three on chat. Their decode rates differ by 3.73× and 3.36× respectively, with different continuations. They can route to different experts. This is a runtime comparison with offload enabled. It does not measure the ratio against fully resident MLX.

The two single-pass MetalPort MTP requests matched direct output exactly at 43.8 and 32.8 tokens/s. The system showed memory pressure around this experiment, so these rows are diagnostic only. The MTP run was stopped before completing the long prompts.

## Memory and long-context limits

Full-resident MLX hit sustained memory pressure and heavy paging before the first token. We stopped it, then used mlx-vlm's own expert offload with an 8 GiB cache. It splits stacked tensors into 40 layers of 256 experts each. Its one-pass 4K code and 16K orders runs took 51.54 s and 113.00 s total, respectively. The memory guard stopped its 32K timing attempt.

For Inferrax, a 16 GiB cache on 16K orders took 56.48 s to the first token and 64.10 s overall with memory pressure. Its first ten output tokens matched the 8 GiB run before diverging. The 16 GiB stress test was stopped before completing 32K. The 12 GiB test hit the memory guard during 16K. These observations argue against reserving the largest possible cache for every request.

## Is output stable with the same cache?

The initial 4K code runs differed after ten tokens. To control preceding requests we ran two fresh processes at each of 8 and 12 GiB. Each processed the same 22-token warmup followed immediately by the same 4,096 IDs, with 192 greedy outputs and zero prompt cache hits. The [scheduler uses greedy sampling](https://github.com/erfanzar/inferrax/blob/73e865941808c9824c820388ad6aa9ae50ac0fb4/src/scheduler.rs#L171).

| Expert cache | First total | Second total | Common output prefix within setting |
| --- | ---: | ---: | ---: |
| 8 GiB | 24.97 s | 19.16 s | 83 / 192 |
| 12 GiB | 22.34 s | 22.66 s | 14 / 192 |

These are the rows with indices 1 and 2 in the 4K code evidence. The variation persists with fixed cache size and request order. This does not establish its cause or whether one answer is better. A deterministic test would need to compare token logits at the first disagreement, keeping the preceding tokens fixed. The short tests alone cannot establish long-context parity.

## Other runtimes

The [archived Splash comparison](SPLASH_DENSE.md#archived-same-m5-context) used the same 16K and 32K prompt hashes but a different server timing boundary and decoding settings. Its numbers are separate.

## Answer checks

Each prompt requests one bare JSON value with thinking disabled and a 128-token limit. Parsed objects ignore key order and whitespace. Markdown fences, explanations, truncation or wrong values fail. The suite covers three coding, three reasoning, three multilingual and three retrieval questions. This is a small diagnostic, not a general quality ranking.

| Runtime | Correct on common 11 | Correct at 32K | Total correct | Parseable JSON |
| --- | ---: | ---: | ---: | ---: |
| MetalPort direct | 7/11 | Yes | 8/12 | 11/12 |
| Inferrax 8 GiB | 5/11 | Yes | 6/12 | 8/12 |
| MLX with 8 GiB expert offload | 5/11 | Memory guard | 5/11 | 8/11 |

All three passed 4K and 16K retrieval. MetalPort's two additional passes came from binary search and a Thai response. Inferrax wrapped the Thai response in a Markdown fence. A formatting failure counts separately from a wrong value when interpreting the result. The two 4-bit engines passed the same five common checks.

## How to read the evidence

The [JSON](../evidence/engine/inferrax-m5.json) contains hashes, counts, timings, output agreement and scores. `direct` and `inferrax` are the main changing-prompt runs. `mtp` is the optional MetalPort predictor. `mlx` contains the answer checks. `warmdirect`, `warmir8`, `warmir12`, `warmir16` and `warmmlx` identify additional runs. Only the short coding and chat prompts have a discarded full same-prompt warmup. Long requests with index zero in those groups are single measurements. Completed stress rows are retained even when excluded from recommendations. No generated text is published.

The external embedding manifest points to the original shards. For the offload repack we compared dtype, shape and every byte of 94,679 resident tensors and expert slices against the source, totaling 20,614,792,184 bytes. The temporary repack was removed after verification. This rules out a changed stored weight as the explanation for the different continuations. Sampling is greedy, but implementation and arithmetic differences can still change token choices.
