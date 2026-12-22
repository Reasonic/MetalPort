# DeepSeek-V3 on a 32 GB M5

[MetalPort checklist](../../CHECKLIST.md#partial-items) · [50 checks](../../evidence/field/streaming/rounds.json) · [Raw results](../../evidence/field/streaming/)

**P15 passed its last milestone.** On a single Mac, the original DeepSeek-V3 transformer read the pretrained 671B checkpoint on demand and produced two new tokens. With the beginning-of-sequence token and `Hello` as input, both PyTorch builds generated `, I`. This short test exercises prefill, routing and cached decode. At roughly two minutes for the offline run, it is far from interactive.

## What ran

- [Upstream inference code](https://github.com/deepseek-ai/DeepSeek-V3/tree/9b4e9788e4a3a731f7567338ed15d3ec549ce03b/inference) and [original checkpoint](https://huggingface.co/deepseek-ai/DeepSeek-V3/tree/e815299b0bcbac849fa540c768ef21845365c9eb). The runner checked all 163 headers. Main inference maps 90,427 fields including scales across 160 shards, with 671,026,419,200 parameters excluding scales. The auxiliary multi-token prediction layer is outside the upstream autoregressive inference model.
- All 61 transformer layers, including three dense layers and 58 mixture-of-experts layers. Each router chose eight of 256 experts per position. The loader checked the entire rank-local parameter mapping, then read the embedding, dense and shared weights, all selected experts and the output head. It never fetched the entire 673 GB of main weights. Inactive experts were checked for layout only.
- Both tensor-parallel ranks on **one physical M5**. Each owned 128 routed experts per layer. The ranks used CPU-staged Gloo communication with 362 reductions and two gathers per rank during generation. Automatic PyTorch MPS fallback was off. Independent accelerators and NCCL remain unverified. [DeepSeek-R1 has a separate benchmark](R1.md).
- The runner instantiated the original model on the meta device and materialized the active weights through [scoped inference hooks](../../metalport/rank_stream.py). Metal decoded E4M3 weights using the original 128 × 128 FP32 scales into BF16. Attention used the original rotary settings, batch size one and cache capacity sized for the run. Both latent KV and positional caches persisted across calls at every layer.

## Results and limits

| Input and build | Generated IDs | Distinct weight ranges | Active bytes | Offline repeat |
| --- | --- | ---: | ---: | ---: |
| [Hello without BOS, 2.9.1](../../evidence/field/streaming/bare-verify.json) | 19923, 19923 | 846 | 39,521,833,312 | 80.34 s |
| [BOS + Hello, 2.9.1](../../evidence/field/streaming/bos-2.9.1-verify.json) | 14, 342 | 1,660 | 74,938,792,288 | 131.33 s |
| [BOS + Hello, 2.14.0](../../evidence/field/streaming/bos-2.14.0-verify.json) | 14, 342 | 1,660 | 74,938,792,288 | 120.87 s |

Times are observations of the slower worker, including verification, file reads and synchronization. The BOS runs overlapped and shared a cache. Initial runs also fetched missing files. Use these results for compatibility checks only.

The bare prompt repeated the input token. Adding BOS exercised different expert sets and produced two distinct tokens. Each offline repeat matched its original rank reports for all logit hashes (129,280 values per step), top five, generated IDs, routes and active cache hashes. The repeats also verified that decode left the previous cache prefix intact. The first 2.9.1 runs predate that additional prefix assertion.

**Different builds took different paths.** The bare 2.9.1 weight lock stopped 2.14.0 at layer index 11 when it needed an unrecorded expert. On the BOS input the two builds selected different sets at 22 of 174 layer-position pairs. They each needed 25 ranges absent from the other lock. Use a separate manifest per build. Same-build repeatability and matching tokens across builds do not establish CUDA parity or language quality.

### Independent numerical check

For each MoE layer we took the first returned expert ID for the first BOS position, without assuming the router sorts its output. All **174 matrices per build** matched CPU FP8 conversion and explicit scale expansion exactly after BF16 rounding. On four seeded synthetic input vectors per expert, the largest relative L2 error of the original BF16 expert against an independent CPU FP32 calculation was **0.538% or less** on both [2.9.1](../../evidence/field/streaming/experts-2.9.1.json) and [2.14.0](../../evidence/field/streaming/experts-2.14.0.json). This samples one expert per layer. The complete model has no independent end-to-end reference here.

## Four new pretrained checkpoints

The [Mamba runner](mamba_stream.py) pins source and weight digests. These are four previously untested checkpoints from the same upstream project as earlier smaller Mamba tests. The hybrid model adds attention to the state-space path. Each unchanged upstream model called CUDA APIs through MetalPort. We compared layer streaming with fully resident MetalPort inference using the same dtype, prompts and cache policy.

| Checkpoint | Layers | Precision | Matching logits per build |
| --- | ---: | --- | ---: |
| [Mamba2 370M](https://huggingface.co/state-spaces/mamba2-370m) | 48 | FP32 | 603,456 / 603,456 |
| [Mamba2 780M](https://huggingface.co/state-spaces/mamba2-780m) | 48 | FP32 | 603,456 / 603,456 |
| [Mamba 790M](https://huggingface.co/state-spaces/mamba-790m) | 48 | FP32 | 603,360 / 603,360 |
| [Mamba2Attn 2.7B](https://huggingface.co/state-spaces/mamba2attn-2.7b) | 64 | FP16 | 603,456 / 603,456 |

Each run used three prompts and four greedy predictions per prompt. The two builds together matched **4,827,456 logits** under the default cache policy. The comparison checks the effect of streaming. Both sides use the same MetalPort kernels and share any upstream cache errors.

### Hybrid attention and convolution

The hybrid checkpoint needed a dense [FlashAttention rotary adapter](../../metalport/flash_rotary.py) and a fix for packed Q/K/V views whose strides differ only on singleton dimensions. The adapter supports dense inference, scalar offsets, interleaved and split pairs, and widths divisible by 16. Overlapping writes, training and XPos remain unsupported.

An independent [cache diagnostic](hybrid_cache.py) found that this upstream revision saved convolved activations as the history for the next convolution. With six pretrained attention layers and prefix lengths 1, 5 and 10, switching just the history to raw projection inputs reduced the maximum FP32 relative output error against full-prefix computation from 0.913 to below 0.00000147 on both builds.

The optional `raw_prefill_history` context captures only the final input window for each projection. It validates all destinations before writing. It requires explicitly identified projection and state bindings for a single prefill. The default preserves upstream behavior.

| Hybrid FP16 run | Worst relative L2 logit error vs full sequence | Same top choice |
| --- | ---: | ---: |
| [Default 2.9.1](../../evidence/field/streaming/mamba2attn-2.7b-2.9.1.json) | 2.0594% | 12/12 |
| [Raw history 2.9.1](../../evidence/field/streaming/raw-mamba2attn-2.7b-2.9.1.json) | 0.0504% | 12/12 |
| [Default 2.14.0](../../evidence/field/streaming/mamba2attn-2.7b-2.14.0.json) | 2.0845% | 12/12 |
| [Raw history 2.14.0](../../evidence/field/streaming/raw-mamba2attn-2.7b-2.14.0.json) | 0.0546% | 12/12 |

The control evaluates the complete sequence using the same generated token history. Each error is the maximum over the three prompts. These are short numerical checks, with no task-level accuracy measurement.

## How the 50 rounds were counted

Each round addresses one testable behavior or checkpoint. The [ledger](../../evidence/field/streaming/rounds.json) identifies the individual cases. Several share one implementation change. The count includes validation work, and does not imply 50 unrelated bugs or 50 new models.

| Rounds | Work and outcome |
| --- | --- |
| 1–10 | [Partition and load contracts](../../tests/test_rank_stream.py). Prevented a CPU checkpoint alias and rejected gradient-enabled loading after both failed initially. |
| 11–20 | Scoped parameter lifetime. Fixed empty plans, mixed training mode, caller mutation of the field plan and duplicate module hooks. Verified cleanup on failures, direct parent reads and persistent state. |
| 21–30 | Compared replicated and sliced FP8 matrices with CPU references, including row and column splits inside a 128-element scale tile. |
| 31–40 | [Checkpoint reader](../../tests/test_v3_stream.py). Checked file boundaries, scale offsets, range digests, missing data, unused fields and cache mutations. |
| 41–44 | [Rotary handling](../../tests/test_flash_rotary.py). Tested pairing conventions, shared views, cache growth and offset decoding. |
| 45–46 | Full V3 generation and offline repeats, then the BOS prompt on both builds. The cross-build bare lock rejection is recorded above. |
| 47–50 | Four previously untested pretrained Mamba checkpoints. Tested the hybrid cache separately with the upstream policy and an explicit raw history correction. |

The expanded regression suite passed 260/260 tests on PyTorch 2.9.1. On 2.14.0 it passed 256 with four skips, one requiring Transformers 4.57 and three requiring the validated decode fusion runtime. All four ran successfully on 2.9.1.

## Reproduce

Use a checkout at the repository root, a Metal-capable Mac, Python with MPS-enabled PyTorch and Gloo, and curl. The main environment used PyTorch 2.9.1, Transformers 4.57.3, einops 0.8.1 and llvmlite 0.48.0. The second used PyTorch 2.14.0, Transformers 5.25.1, einops 0.8.2 and llvmlite 0.47.0. The following commands target the first build.

```sh
python -m pip install -e '.[compiler]' torch==2.9.1 transformers==4.57.3 einops==0.8.1
export PYTORCH_ENABLE_MPS_FALLBACK=0
PYTHONPATH=.:tests python -m unittest -v test_rank_stream test_v3_stream test_flash_rotary
```

**Storage and network.** The two-token BOS example uses approximately 75 GB of weight ranges plus metadata. Other prompts can pull many more experts. The cache grows across runs. The four Mamba checkpoints add about 11 GB. Only use `--download` with sufficient disk space, bandwidth and permission to use the original weights. No model weights are included in this repository.

```sh
cache=.cache/v3-stream
e=evidence/field/streaming
build=2.9.1
out=.cache/v3-reproduction
mkdir -p "$out"
python -c 'from benchmarks.frontier.fetch import deepseek; deepseek(fetch=True)'
python -m benchmarks.field.v3_stream "$cache" "$out/live" \
    --download --prompt 0 19923 --lock "$e/bos-$build-lock.json"
python -m benchmarks.field.v3_stream "$cache" "$out/repeat" \
    --prompt 0 19923 --lock "$e/bos-$build-lock.json"
python -m benchmarks.field.v3_verify "$cache" "$out/live" --repeat "$out/repeat"
python -m benchmarks.field.v3_experts "$cache" "$out/live" \
    "$e/bos-$build-lock.json" "$out/experts.json"
```

The lock checks SHA-256 digests of previously observed ranges. It rejects unseen routes before fetching an expert. For a new prompt, omit `--lock` on the initial download and use a fresh output directory. Create a local manifest with `python -m benchmarks.field.v3_verify "$cache" "$out/live" --write-lock "$out/new-lock.json"`. This records your own first read. It does not independently authenticate the downloaded bytes. The original index, tokenizer and combined header digest are pinned separately. For an exact comparison against the published run, replace `"$out/live"` in the repeat verification command with `"$e/bos-$build"`.

```sh
for m in mamba2-370m mamba2-780m mamba-790m mamba2attn-2.7b
do
    python -m benchmarks.field.mamba_stream "$cache" "$m" "$out/$m.json" --download
done
python -m benchmarks.field.mamba_stream "$cache" mamba2attn-2.7b "$out/raw.json" --raw-history
python -m benchmarks.field.hybrid_cache "$cache" "$out/diagnostic.json"
```

The [Mamba script](mamba_stream.py) fetches the pinned upstream Python package into `.cache/round28` and checks the source, config and checkpoint digests before loading. Its optional history correction is specific to the observed input layout. For other models, choose groups that are actually called and keep parameter reads performed by a fused parent inside the parent scope. Use one inference worker per model instance. Training, concurrent calls on the same instance and general CUDA extension compilation are outside this test.
