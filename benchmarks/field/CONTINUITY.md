# Compatibility checks on Apple M5

This panel tests failure recovery and numerical agreement. The M5 has 32 GB of unified memory and runs macOS 26.6.2. The two environments use PyTorch 2.9.1 with Transformers 4.57.3 and PyTorch 2.14.0 with Transformers 5.25.1. We disabled implicit MPS fallback. Some panels ran concurrently, so these results support compatibility claims only.

[Checklist](../../CHECKLIST.md) · [Earlier decoder results](DECODE.md) · [Previously tested CUDA sources](README.md) · [Evidence](../../evidence/field/continuity/)

## Reproduce a check

Use a development checkout with the optional dependencies for the selected panel. The commands assume the pinned checkpoints and kernel fixtures described in the linked panels are already cached. Set these variables in each environment.

```sh
export PYTORCH_ENABLE_MPS_FALLBACK=0
export GLOO_SOCKET_IFNAME=lo0
out=$(mktemp -d)
```

## U11 · Retry a failed graph without consuming a random draw

Call `graph.manual_seed(123)` on a dynamic inference graph to start an isolated MPS sequence. Successful replays advance it. A failed replay leaves the next sample unchanged. The implementation temporarily borrows the default MPS generator, so exclude unrelated MPS draws during seeding and replay. Unseeded replay retains the caller's normal generator behavior.

With `state_mode="journal"`, MetalPort maps slices to the original storage and saves affected rows. When the row mapping is uncertain, the compiler can save the actual view before writing, provided it can prove the view has no internal overlap. It restores snapshots in reverse order because writes through different axes can intersect. Callers must retain exclusive access to these buffers. A device fault or concurrent mutation falls outside this contract.

* The [view panel](journal_views.py) permutes six types of overlapping writes, injects a later bounds failure and retries the update. Across 32 orders, three dtypes, 500 repetitions and two builds, all **96,000 failures** restored the input and **96,000 retries** matched eager execution.
* The [stochastic panel](stochastic.py) wraps seven pretrained torchvision classifiers in input noise and output dropout. It found that in-place activations on fresh convolution and normalization outputs were rejected in journal mode. The compiler now checks that the affected storage was allocated inside the graph. Both builds passed in both state modes. All **896 failures** preserved the caller's history and RNG state. All **896 retries** matched the eager logits, dropout output, selected values and complete history exactly. The classifier weights are real. The inputs are seeded noise.

```sh
python -m benchmarks.field.journal_views "$out/views.json" --orders 32 --repeat 500
python -m benchmarks.field.stochastic "$out/vision.json" --repeat 32
```

## U07 · Differentiate attention twice

The compiled backward pass can now produce Hessian-vector products for supported score programs, including learned indexed tables and repeated indices. The [pretrained layer test](score_training.py) compared first and second derivatives using real Flan-T5-base, T5-base and Swin-base weights. Each build passed 40, 40 and 384 checks respectively, **928 checks** in total. This is layer-level validation. Full training, third derivatives and differentiation through discrete routing remain outside the tested scope.

A BF16 case with FP32 bias and a maximum-score loss exposed a one-ulp change to the winning edges in one of 1,548 rows. The initial relative error in the bias gradient was 0.001029. Computing the square root and reciprocal separately brought it to 0.000000235 on the same case. The independent reference and tolerances stayed unchanged. Metal can still flush subnormal results to zero.

```sh
python -m benchmarks.field.score_training "$out/tables.json" --second --repeat 8 --seed 391411
python -m benchmarks.field.gradients "$out/inverse.jsonl" --second --peak --large --extended \
  --precise-scores --precise-trig --seed 7923092 --count 1
```

## U01 through U04 and U17 · Compiler coverage

* LLVM 20 and 22 expose switch case operands differently. The importer now verifies case values and branch targets and handles the tested NVVM exponential intrinsic. Both compiler environments passed 200 Triton exports and 200 extension wrappers with 256 samples per entry, plus a second export for one wrapper. The extra export contributes 256 additional checks per build.
* [Standalone CUDA binaries](BINARY.md) improved from 21 to **72 of 400** per build. All 400 kernels still ran in each of three PTX container layouts. The runner now guards each previously working entry against regression. Of the 328 remaining rejections, 230 first failed a metadata or layout check. Successfully reading the metadata would still leave unverified instructions.
* [U04-B](../cupy/RESTORED.md) stays at 199/200 unedited builds. The incomplete CUDA in case 5 has no valid upstream launch. The deliberately unsafe launch in case 104 must still be rejected. Edited sources stay in the separate repair experiment.

```sh
python -m benchmarks.field.binary "$out/binary.json" --seed 984173
python -m benchmarks.field.binary_stride "$out/stride.json" --repeat 128 --seed 16728300
python -m benchmarks.field.verify_binary "$out/binary.json" --root .cache/binary
```

## P15, U15 and U16 · Local workers

The [rooted collective tests](root_collectives.py) rotate the root across reduce, gather and scatter. Both mixed CPU/MPS and all-MPS configurations ran with two and four local Gloo ranks on each build. This gave **7,200 collective calls**, counting each operation once across participants. All 64 injected mismatches were rejected and the next valid calls succeeded. Staging through host memory on one GPU leaves independent-device and NCCL behavior unverified.

```sh
python -m benchmarks.field.root_collectives "$out/root.json" --world 4 --device mixed --count 300
```

## U12 · Compare the same source graph

[ONNXGraph](../../metalport/onnx_graph.py) supports a limited set of opset 17 and 18 FP32 inference operations. The [interchange test](interchange.py) exported seven pretrained classifiers, then compared the MetalPort MPS outputs with CPU ONNX Runtime 1.23.2 on batches of one, two and three. **All 42 top-five rankings matched** across the two builds. The [transformer panel](interchange_transformers.py) adds nine pretrained ViT, Swin and DINOv2 checkpoints. All **54 outputs** matched the independent CPU PyTorch and ONNX Runtime references within the relative L2 threshold of 0.00005. Worst errors were 0.00000894 and 0.00000953 respectively. The four classification heads matched all 12 top-five rankings. Backbone comparisons used the complete hidden states. Two DINOv2 variants with register tokens required a size-based antialiased resize. The standalone exporter maps that operation to opset 18 and tests a 224 × 280 input so the resize actually changes both dimensions. The graph importer keeps floating-point activations on MPS and bounds host index metadata. See [classifier](../../evidence/field/continuity/onnx-classifiers.json) and [transformer results](../../evidence/field/continuity/onnx-transformers.json).

The newer exporter emits `GreaterOrEqual` and boolean-to-integer casts to construct the Swin window mask. MetalPort limits this host metadata to 65,536 elements and moves the resulting floating mask onto MPS. The [second classifier run](../../evidence/field/continuity/onnx-classifiers-2.14.0.json) and [second transformer run](../../evidence/field/continuity/onnx-transformers-2.14.0.json) use new exports of the same checkpoints. TensorRT engine execution remains blocked on this Mac.

```sh
python -m benchmarks.field.interchange_transformers "$out/transformers.json"
python -m benchmarks.field.interchange export "$out/bundle"
python -m benchmarks.field.interchange verify "$out/bundle" "$out/onnx.json"
```

To collect the missing NVIDIA comparison, transfer the same bundle to a CUDA host with TensorRT installed and run the first command there. Transfer the resulting references back to the Mac for the second command. The collector builds its own local engine using the [TensorRT Python API](https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/python-api-docs.html) and a [dynamic batch profile](https://docs.nvidia.com/deeplearning/tensorrt/latest/_static/python-api/infer/Core/OptimizationProfile.html). The NVIDIA path has not been run here.

```sh
python -m benchmarks.field.interchange collect bundle references
python -m benchmarks.field.interchange verify bundle paired.json --references references
```

## Cached generation

The [automatic policy](../../evidence/field/continuity/decode-auto.json) uses `fuse_attention="auto"` in dynamic capture. In the 48 eager configurations it fused eligible score operations, including the tested FP32 ALiBi pattern. The other 44 configurations retained native SDPA. Across all 92 tests it matched eager cached logits, cache state and any requested attention maps exactly. This covered **22,540 replays, 40,572 choices, 254,800 score calls and 276 rejected invalid inputs**. Six [additional configurations](../../evidence/field/continuity/decode-additional.json) passed another 408 replays and 714 choices. These are correctness checks under concurrent load.

The [decoder runner](cache_decode.py) accepts `--live` for separate prompt and single-token graphs. The attention mask's symbolic key length determines the visible KV prefix and the cache's reported length. Keeping a spare storage slot avoids specializing the older exporter on whether the view fills its allocation. The caller must supply the correct position and mask length. Ordinary cached evaluation and recomputing the entire prefix can still use different reduction orders.

In the [live-prefix panel](../../evidence/field/continuity/decode-live-held.json), the first attempt on one BLOOMZ configuration rejected a mutation. After the fix, all 92 configurations matched eager cached execution across **9,200 replays and 16,100 token choices**. Of the 24 also checked against full-prefix recomputation, three missed that extra test in the same way as eager cached PyTorch. The original rejection and its retry are stored together.

### What went wrong with full fusion

The [development sweep](../../evidence/field/continuity/decode-series.json) sampled 448 configurations across 12 pretrained decoders, including earlier revisions. It used different attention policies, capacities, dtypes and inputs, with up to 96 continuation steps. **412 passed every requested comparison**. Across completed choices, 258,111 of 258,113 matched cached eager MPS. The configuration rejected before inference contributed no choices.

| Original policy | Configurations | Passed all requested checks | Remaining findings |
| --- | ---: | ---: | --- |
| Full SDPA fusion | 143 | 124 | 19 numerical or token mismatches |
| Retain native SDPA order | 132 | 121 | 11 uncached comparison failures |
| Fuse eager score operations | 173 | 167 | 5 uncached comparison failures and one unrecognized BLOOMZ graph |

All 36 misses repeated with staged writes instead of the journal. Retaining native SDPA fixed all **19/19** full-fusion misses on their original inputs. Both changed choices came from Pythia-160M-deduped (local key `neo`). The [automatic-policy controls](../../evidence/field/continuity/decode-controls.json) reran all 36 configurations, covering 16,166 exact cached replays and 28,473/28,473 choices. The 16 uncached discrepancies also occurred in eager PyTorch, with identical match counts and errors. They persisted with [active prefixes](../../evidence/field/continuity/decode-live-check.json). Use `fuse_attention="auto"` when cached eager agreement matters.

Each sweep record contains the model, command options and runtime hash. Version 0 means PyTorch 2.9.1 and version 1 means 2.14.0. To reproduce one changed choice, run the following command with 2.14.0, then add `--auto` for the control.

```sh
python -m benchmarks.field.cache_decode "$out/neo.json" neo --steps 24 --capacity 256 --trials 8 --seed 82218 --impl sdpa --journal
```

For the separate automatic policy and active-prefix panels, run these examples.

```sh
python -m benchmarks.field.cache_decode "$out/decoder.json" neo pythia small coder smol gpt \
  --auto --weights --journal --steps 32 --capacity 128 --trials 5 --seed 992801
python -m benchmarks.field.cache_decode "$out/bloomz.json" bloomz --root .cache/continuum \
  --auto --live --weights --journal --oracle --steps 16 --capacity 128 --trials 4 --seed 1067202
```

## Mixed convolution and attention

[LiquidAI LFM2-350M](hybrid-lock.json) combines ten short convolution layers with six attention layers. The [runner](hybrid.py) uses the original Transformers 5.25.1 model and its PyTorch convolution implementation on MPS. It constructs views for a static KV cache and a separate convolution history. The reference is the unwrapped model with its ordinary growing cache.

The [fixed-capacity run](../../evidence/field/continuity/hybrid-fixed.json) matched the equivalent static eager computation on every replay, yet **six of 24 configurations** missed the independent growing-cache gate. With BF16, two choices changed in each state mode. FP16 also exceeded the error limit. Reading only occupied positions brought all **24/24 configurations** within the unchanged limits. The [live-prefix run](../../evidence/field/continuity/hybrid-live.json) matched **4,800/4,800 choices**, with zero measured relative logit error. All 3,600 replays matched static eager output and both caches exactly. All 576 negative or out-of-range position tests preserved the buffers. A silent device fault or external mutation is outside this contract.

The matrix uses FP32, FP16 and BF16, eager and SDPA attention, staged and journal updates, and either eight text prompts or four random token batches. Download the three pinned files listed in the lock into `.cache/continuum/lfm`. The runner verifies the hashes. Omit `--live` for the fixed-width control.

```sh
python -m benchmarks.field.hybrid "$out/lfm.json" --live --steps 24 --seed 930771 --journal --dtype bfloat16
```

## State-space models

The [upstream Mamba2-130M application](../../validation/round28/run.py) used the original sources and weights pinned in that runner. MetalPort maps direct imports of the Python convolution API to PyTorch operations. The model's scan runs on Metal. A scoped import fallback handles two decoder output aliases removed from Transformers 5. The original FP16 CLI generated the same eight IDs on both builds, using 96 convolution prefill calls and 672 updates on each build. Its CUDA graph wrapper used eager execution.

The [streaming runner](recurrent.py) compared cached token-by-token computation with an independent full forward using the combined scan path. Each build tested eight text prompts and 48 seeded batches, with 64 continuation steps. The [2.9.1](../../evidence/field/continuity/recurrent-2.9.1.json) and [2.14.0](../../evidence/field/continuity/recurrent-2.14.0.json) runs matched **13,520/13,520 choices**. Maximum relative L2 error was below 0.0000043 for logits and 0.0000019 for the final states. This covers inference on this checkpoint and the public function signatures in [the adapter](../../metalport/causal_conv.py).

```sh
python -m benchmarks.field.recurrent "$out/mamba.json" --steps 64 --trials 48
```

## Packed state

[The same runner](recurrent.py) packs unequal prompts into a single sequence, checks the split convolution and scan states, then continues decoding. Every segment of the packed scan runs in a single Metal dispatch. A separate incremental run processes each member alone. The reported choices compare both computations at the same prefix.

| Mamba2-130M FP32 panel, both builds | Choices matching isolated computation |
| --- | ---: |
| 144 random batches and two prompt groups, 64 steps | 66,559 / 66,560 |
| 96 random batches and two prompt groups, 32 steps | 22,704 / 22,704 |

The [one disagreement](../../evidence/field/continuity/packed-retry.json) occurred on 2.14.0 in group 61, member 4 at step 11. The isolated incremental path selected 1986 over 530 by one FP32 spacing. Packed execution, batching the separately prepared states again, and a complete forward pass selected 530. This isolates sensitivity to batching. The maximum relative error across logits and state was below 0.00003. The token mismatch still counts.

```sh
python -m benchmarks.field.recurrent "$out/packed.json" --packed --steps 64 --trials 144 --seed 652201
python -m benchmarks.field.recurrent "$out/near-tie.json" --packed --steps 64 --trials 144 --seed 652201 --case 61
python -m benchmarks.field.recurrent "$out/packed-extra.json" --packed --steps 32 --trials 96 --seed 7361021
```

The installed-wheel rerun of this same group matched [325/325 on 2.9.1](../../evidence/field/continuity/wheel-tie-2.9.1.json) and [324/325 on 2.14.0](../../evidence/field/continuity/wheel-tie-2.14.0.json). The second run reproduced the original logits for all four controls and returned a failing exit status. Use the case command above to check a new runtime.

## Indexed accumulation

The [ensemble test](ensemble.py) accumulates class probabilities with `index_add_` and top-five votes with `scatter_add_`. Images can share the same destination. A late invalid index must leave both buffers unchanged. Across seven pretrained classifiers on both builds, all **1,344 failed attempts** restored both buffers and all retries reproduced the eager logits and votes. All **23,520 votes** agreed. The probability accumulations differed from CPU FP64 by less than 0.000000173 relative L2. This checks repeated destinations and rollback on seeded inputs, without measuring classification accuracy.

```sh
python -m benchmarks.field.ensemble "$out/ensemble.json" --repeat 96
```

## Encoder and decoder caches

The [encoder-decoder test](seq2seq.py) keeps encoder cross-attention projections read-only while updating the decoder's self-attention cache. It uses pretrained BART-base, Flan-T5-small, Flan-T5-base and T5-base. Each model and build ran 18 batches of one to three sequences, with varying source lengths and 32 decoding steps. One cache policy exposes the full masked capacity. The other exposes only the active prefix with a minimum view width of two.

| Cache | Dtype | Exact replays vs eager cached MPS | Choices vs full prefix |
| --- | --- | ---: | ---: |
| Fixed | FP32 | 4,608 / 4,608 | 9,216 / 9,216 |
| Active | FP32 | 4,608 / 4,608 | 9,216 / 9,216 |
| Fixed | BF16 | 4,608 / 4,608 | 9,178 / 9,216 |
| Active | BF16 | 4,608 / 4,608 | 9,178 / 9,216 |

All **1,152** invalid positions left both caches unchanged. Replay compared every logit and cache entry exactly with eager cached inference. The 38 BF16 differences per policy also occur in eager cached inference compared with recalculating the prefix. The independent comparison remains enabled, so a differing choice can give a failing exit status. Shortening the visible cache fixed the LFM2 control above but did not resolve these BF16 differences.

```sh
python -m benchmarks.field.seq2seq "$out/t5.json" flanbase --steps 32 --trials 18 --live
```

Use `bart`, `flan` or `t5base` for the other checkpoints, add `--dtype bfloat16` for BF16 or omit `--live` for fixed capacity. See the [FP32](../../evidence/field/continuity/seq2seq-live-float32.json) and [BF16](../../evidence/field/continuity/seq2seq-live-bfloat16.json) results.

## Attention gradient controls

`score_backend="native"` uses the compiled modifier with materialized FP32 scores, native MPS softmax and value projection. It compensates the query-key product for supported hard score boundaries and trigonometric maxima. `score_backend="compensated"` applies that extra work to every dot product. Both paths cap each score matrix at 16,777,216 entries. A single full-size FP32 matrix takes 64 MiB before temporary tensors and saved activations. The default streaming implementation avoids this allocation.

On T5-base, Flan-T5-base and Swin-base the native policy passed **42,688/42,688** layer checks across both builds, split evenly between peak-gradient and second-order tests. Compensating every dot missed **7/18,560** separate peak checks against eager MPS. These scores come from pretrained layers using seeded test inputs. They measure numerical agreement rather than training convergence.

The randomized tests differentiate through the returned maximum as well as the attention output. A change in the last bit can redirect the gradient to another edge. The precise CPU control evaluates the dot product and trigonometric functions in higher precision before rounding to FP32.

| Synthetic FP32 test across both builds | Passed |
| --- | ---: |
| Streaming, precise CPU control | 7,200 / 7,200 |
| Native policy, precise CPU control | 7,198 / 7,200 |
| Compensated dots, precise CPU control | 7,200 / 7,200 |
| Compensated dots, new seeds and precise CPU control | 7,200 / 7,200 |
| Native policy, ordinary CPU FP32 control | 7,080 / 7,200 |

On a 16,384-key case (seed 23943254), a score of 0.312499970 moved to 0.312500060. Compensation reduced the bias-gradient error from approximately 0.00287 to under 0.000003. The native policy still differed on a distance maximum at seed 23944277 on both builds. Neither implementation promises identical tie resolution across devices. See the [pretrained checks](../../evidence/field/continuity/training-2.14.0.json) and [randomized checks](../../evidence/field/continuity/maps-2.14.0.json), including earlier attempts.

```sh
python -m benchmarks.field.score_training "$out/peak.json" --native-scores --peak --seed 1900403 --repeat 64
python -m benchmarks.field.score_training "$out/hvp.json" --native-scores --second --seed 1900403 --repeat 64
python -m benchmarks.field.gradients "$out/maps.jsonl" --second --peak --fp32 --precise-trig --precise-scores \
  --native-scores --seed 23944277 --count 1
```

For the pretrained runs, repeat with seed and repeat pairs (1643308, 32), (4892119, 64) and (17650319, 24). The compensated peak panel excludes the last pair. The synthetic panel starts at 23935100 or 34197000. Use `--wide`, `--large`, `--decode` and the default shapes in that order with 320, 256, 192 and 432 cases. For each shape, run the default modifiers, `--extended` and `--activations`. Add 1,000 to the starting seed after each group of cases. Replace `--native-scores` with `--compensated` to test all compensated products. Omit both for streaming.

## Local sharding

The [rank test](ranks.py) uses the upstream DeepSeek-V3 implementation with **seeded weights in a reduced eight-layer model**, widths 128 to 512 and two or four local workers. With ordinary partitioned row projections, [four of 3,456 prompt batches](../../evidence/field/continuity/longranks.json) exceeded the 0.0001 relative error gate. All four involved prompt 741. Compensating the RMS calculation alone left the disagreement. Token choices matched.

An optional diagnostic gathers each projection's input shards in order and evaluates the full projection. The [replicated policy](../../evidence/field/continuity/ordered.json) caches the selected full weights on every rank. The [balanced policy](../../evidence/field/continuity/balanced.json) rotates ownership and broadcasts the output. **Both passed 1,728/1,728 prompt batches** and eight targeted reruns each, with worst relative error below 0.000002005. At width 512 with four workers, the maximum extra cached weight storage per worker fell from 13 MiB to 3.5 MiB. This excludes the original weights, communication buffers and staging. Gathering and broadcasting can be expensive. These are single-Mac numerical controls.

```sh
python -m benchmarks.field.ranks "$out/ranks" --world 2 --layers 8 --dim 512 --seed 429610 \
  --offset 741 --count 1 --balanced-rows
```

## Compiler stress

The [2.9.1](../../evidence/field/continuity/stress-2.9.1.json) and [2.14.0](../../evidence/field/continuity/stress-2.14.0.json) stress runs made 635,531 direct calls, 373,178 CuPy calls, 161,805 extension calls including secondary exports and 62,600 Triton calls without a recorded failure. These are repeated inputs to known cases, so they do not increase the count of supported kernels. Separate fixed-count panels checked 82,800 reduction calls and five restored CuPy callers with 64 samples per build. See the [atomic addition control](BINARY.md#atomic-addition-and-the-strict-audit) for the strict binary audit discrepancy.

## Encoder interchange

The [encoder runner](interchange_transformers.py) checks nine vision encoders, 16 text encoders and four Whisper encoders against both CPU eager PyTorch and ONNX Runtime. It exercises temporal convolution and pooling, bounded integer indexing and dynamic text lengths. Text inputs are token IDs and Whisper inputs are Mel features. The check covers encoder outputs, without evaluating transcription or language quality.

All **174** comparisons passed at batches one through three on both builds. The nine vision encoders above count once here. An installed wheel passed **58/58** further comparisons with batch four, fresh inputs and text lengths up to 255. Across both panels the largest relative L2 error was under 0.0000104. The seven original classifier checks are separate. The exported graphs are trusted, single-input and single-output. This does not validate TensorRT engines.

```sh
python -m benchmarks.field.interchange_transformers "$out/text.json" --text --batches 4 --seed 6875331
```

Use `--extra-text` or `--audio` for the other text and speech groups. Omit the group flag for vision.

## Installed wheel

We built a local wheel, installed it in a separate directory and checked the runtime source and Metal assets against the checkout. The [unit suite](../../evidence/field/continuity/tests.json) discovered 1,023 tests per environment. Both the checkout and installed wheel had the same results.

| Environment | Passed | Skipped | Failed |
| --- | ---: | ---: | ---: |
| PyTorch 2.9.1, Transformers 4.57.3 | 1,022 | 1 | 0 |
| PyTorch 2.14.0, Transformers 5.25.1 | 987 | 36 | 0 |

No test was skipped on both builds. The native stream handoff test skipped on 2.9.1 ran on 2.14.0. The other skips include version and backend checks and optional video dependencies. The installed wheel runs used an isolated package path with the checkout available for the benchmark scripts.

* [BART and T5 through the final cache slot](../../evidence/field/continuity/wheel-seq.json) passed 4,608 exact FP32 replays and 9,216/9,216 choices against recomputation. All 192 invalid attempts preserved both caches.
* [Real text prompts](../../evidence/field/continuity/wheel-textgen.json) covered translation, summarization and question answering on Flan-T5-base and T5-base. The six batches included 12 prompts with different input lengths. Both builds and both FP32 and BF16 matched Transformers `generate()` on **96/96 sequences, 1,136 tokens**. Of these, 84 reached EOS and 12 reached the 24-token limit without EOS. The separate fixed-step check, including positions after EOS, matched 2,304/2,304 uncached choices. This small text panel does not erase the BF16 misses on random inputs.
* [Packed Mamba2 on 2.9.1](../../evidence/field/continuity/wheel-packed-2.9.1.json) and [2.14.0](../../evidence/field/continuity/wheel-packed-2.14.0.json) matched **30,960/30,960** choices across 68 groups at 128 steps. Maximum relative logit error was below 0.000066. The earlier group 61 discrepancy remains in the original panel.
* A final pass with seed 817245 tested the seven classifiers on fresh inputs. All 672 [indexed accumulation retries](../../evidence/field/continuity/wheel-ensemble-2.14.0.json) preserved both buffers on rejection and reproduced all 11,760 votes. All 560 [stochastic retries](../../evidence/field/continuity/wheel-stochastic-2.14.0.json) restored the original history and RNG state before matching eager output. Use 48 and 20 repetitions respectively.

For text generation, place `tokenizer.json` alongside the model files in `.cache/continuum/flanbase` and `.cache/continuum/t5base`. The [lock file](score-lock.json) pins the revisions and hashes. The prompt runner checks those hashes before loading.

```sh
python -m unittest discover -s tests -v
python -m benchmarks.field.seq2seq "$out/final-slot.json" bart --live --capacity 48 --steps 48 --trials 12 --seed 29174531
python -m benchmarks.field.seq2seq "$out/generation.json" flanbase --live --capacity 24 --steps 24 --prompts --dtype bfloat16
python -m benchmarks.field.recurrent "$out/long-packed.json" --packed --steps 128 --trials 32 --seed 8901281
```

### Long attention gradients

The two T5 encoders used 12 heads with batch one at lengths 255, 256, 257, 511, 512, 513, 1,023, 1,024, 1,025 and 1,182. The last case has 16,765,488 scores, just below the 16,777,216-entry limit. Both peak and second-order checks used the pretrained projections and relative bias tables.

On the same 80 checks per backend, [streaming](../../evidence/field/continuity/wheel-wide-streaming.json) and [native](../../evidence/field/continuity/wheel-wide-native.json) passed against eager MPS. Maximum relative errors across all outputs and gradients were 0.00019346 or less for streaming and 0.000000982 or less for native. A [four-repeat native run](../../evidence/field/continuity/wheel-t5wide.json) passed 320/320 checks with worst error under 0.00000148. It shares some samples with the paired run. The limits and the eager reference were unchanged.

```sh
python -m benchmarks.field.score_training "$out/long.json" --models flanbase t5base \
  --lengths 255 256 257 511 512 513 1023 1024 1025 1182 --native-scores --peak --repeat 1 --seed 648391
```

Exchange `--peak` for `--second` to check second derivatives. Omit `--native-scores` to run streaming. The binary checks also ran from the wheel with the optional compiler extra. See the [repeated atomic test](BINARY.md#atomic-addition-and-the-strict-audit) for the strict audit finding on both installed builds.

### Longer generation and failure controls

The [96-step LFM2-350M run](../../evidence/field/continuity/wheel-hybrid.json) used Transformers 5.25.1 with active prefix lengths and journaled state. FP32, BF16 and FP16 each ran with eager and SDPA attention on eight text prompts and four seeded batches. One batch filled the cache exactly. The wheel matched **9,312/9,312** growing-cache choices, with zero measured relative logit error. All 6,984 replays matched the eager static computation including both state buffers. All 288 invalid positions preserved state.

The [Pythia controls](../../evidence/field/continuity/wheel-pythia.json) replayed both token changes from the decoder sweep on the final wheel. Full fusion matched 374/375 choices on 2.14.0 and 1,094/1,095 on 2.9.1. Automatic attention matched 1,470/1,470 and all 784 cached replays exactly. This is a targeted rerun of known differences, so it does not estimate a failure rate for other prompts.

```sh
python -m benchmarks.field.hybrid "$out/long-lfm.json" --journal --live --steps 96 --capacity 192 \
  --seed 310782 --dtype bfloat16 --impl sdpa --prompts
python -m benchmarks.field.cache_decode "$out/neo-2.9.json" neo --steps 72 --capacity 128 \
  --trials 8 --seed 82398 --impl sdpa --journal --auto
```

The [installed decoder panel](../../evidence/field/continuity/wheel-cached.json) checked active-prefix replay on eight text prompts per decoder across 12 pretrained models and both builds. With eager attention, automatic score fusion and returned attention maps, the wheel matched all **3,264 cached replays and choices**, executed 70,720 score calls and rejected 72 invalid inputs. This comparison uses the same cache policy on both sides.

```sh
python -m benchmarks.field.cache_decode "$out/text-a.json" neo pythia small coder smol gpt \
  --steps 16 --capacity 128 --seed 483119 --impl eager --auto --live --journal --prompts --weights
python -m benchmarks.field.cache_decode "$out/text-b.json" code q2 q3 swallow med bloomz --root .cache/continuum \
  --steps 16 --capacity 128 --seed 483119 --impl eager --auto --live --journal --prompts --weights
```

## Audit the evidence

From a checkout with the recorded JSON files, run the offline audit with assertions enabled.

```sh
python -m benchmarks.field.verify_continuity
```

The audit checks counts, model identities, coverage across builds, expected failure controls and numerical gates. It does not execute models. The [evidence directory](../../evidence/field/continuity/) includes multiple development revisions, identified by runtime hashes, and separate wheel results. Do not add overlapping tests, controls or retries to the count of unique models.

The full suite requires optional packages including `scikit-image`, `trimesh` and `onnx` in addition to the compiler dependencies. On the 2.14.0 build, leaving geometry dependencies off the import path caused four import errors. Leaving ONNX off the path skipped eight additional tests. The table above reports results with those dependencies present.
