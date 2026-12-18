# Full decoder replay and attention transfer on Apple M5

**Six decoders agreed on 6,144 of 6,144 greedy token choices.** Five met every FP32 logit and cache check. The larger Pythia checkpoint missed the logit limit in four runs. Eight other pretrained backbones passed both replay and gradient checks. These tests measure compatibility. GPU jobs overlapped, so their timings are unsuitable for speed comparisons.

The test machine was an Apple M5 with 10 GPU cores and 32 GiB of memory running macOS 26.6.2. PyTorch 2.9.1 used Transformers 4.57.3. PyTorch 2.14.0 used Transformers 5.25.1. Implicit PyTorch MPS CPU fallback was disabled. Tokenization, feature preparation, safety checks and reference comparisons can use the CPU.

The [follow-up study](ORDERED.md) tests a separate ATen graph backend, eight additional checkpoints and training with attention dropout. The MPSGraph results below remain unchanged.

## What was held out

This round used 14 of the checkpoints in the [manifest](transfer-lock.json), pinned by repository revision and weight digest. Eight were new development fixtures. Qwen3 was an existing control. Five additional checkpoints were reserved until the first packaged transfer test. They are marked **held out** below. They share architecture families with development fixtures. Subsequent diagnostics on those five are follow-up work.

We used the installed model classes with local safetensors and remote code disabled. The tests exercise CUDA-facing APIs through MetalPort and compare against eager MPS on the same weights. These Transformers models also provide native SDPA implementations. This does not establish that arbitrary CUDA-only projects run unchanged. No NVIDIA execution was measured.

## Decoder replay

The [runner](decoder_replay.py) captures a single token step from token IDs, positions, a supplied mask and an initialized static cache through every decoder block, rotary attention, cache writes and the LM head. It binds one MPSGraph executable per loaded model. Prefill, input updates, token selection and generation control stay outside. Replay uses Metal buffers directly. It does not call the model's Python forward again.

Each build used eight prompts and 64 steps per prompt at capacity 128. The reference and replay caches were independent. Both received the previous reference choice, which keeps comparisons meaningful after any divergence. The test checks logits at every step, the final full KV cache, stable addresses, unchanged prefix and unused slots. An invalid token must fail before any cache changes.

| Checkpoint | Key | FP32 choices matched | Prompt runs passing all checks |
| --- | --- | ---: | ---: |
| EleutherAI Pythia-160M deduped | neo | 1,024 | 16/16 |
| SmolLM2-360M-Instruct | smol | 1,024 | 16/16 |
| Qwen2.5-Coder-0.5B-Instruct | coder | 1,024 | 16/16 |
| Qwen3-0.6B control | qwen3 | 1,024 | 16/16 |
| SmolLM-135M-Instruct · **held out** | small | 1,024 | 16/16 |
| EleutherAI Pythia-410M deduped · **held out** | pythia | 1,024 | 12/16 |

A separate [CUDA-style client](cuda_decoder.py) imports PyTorch and Transformers and calls `torch.cuda.CUDAGraph` and `torch.cuda.graph`. MetalPort's opt-in CLI transformed the entry script. Both builds matched all 32 positions on each of the five new decoders. Each CLI report recorded one graph constructor and one capture. The [decoder evidence](../../evidence/field/decoder-transfer.json) includes compact token digests and per-prompt errors. The shorter client is a separate check.

## Numerical limits

The relative error is the L2 norm of the difference divided by the reference norm, with a floor of 1e-12. [Existing limits](graph_generate.py) apply to both logits and KV tensors. A prediction change, nonfinite value or exceeded limit fails the run.

- **FP32** passed 92/96 prompt runs. Pythia-410M exceeded 5e-5 on two runs per build. The worst relative logit error was 5.63e-5. All KV comparisons passed.
- **FP16 and BF16** were probed separately on neo, smol, coder and qwen3 using the first two prompts and 16 steps on both builds. FP16 passed 3 of 16 prompt runs at 0.002. BF16 passed 0 of 16 at 0.012. Some predictions changed. Both eager and replay produced nonfinite FP16 logits for one Pythia-160M input on PyTorch 2.9.1. The harness records the failing step and stops that prompt. Use FP32 for full decoder experiments.

Layer-by-layer probes on Pythia-410M showed small differences after normalization that grew in later attention blocks. We tested a lower graph optimization level, variance from moments, grouped reductions, centered grouped variance and vector accumulation. Grouped moments improved Pythia-410M to 15/16, with one remaining failure. They increased error against a CPU FP64 control on independent normalization shapes. The shipped path keeps centered variance. The limits and default precision are unchanged.

An early development run mixed two Python and native bridge signatures and crashed. The revised bridge versions the compilation symbol. Final package tests used a separate wheel installation with its matching Objective-C++ source.

## Backbone replay

Each checkpoint ran with two input shapes and four replays per shape per build, including changes to token IDs, masks, image pixels or audio features. All **128 replays** passed at 5e-5. The table gives worst relative errors. Whisper comparisons include both encoder and decoder outputs. The image and audio inputs are synthetic. The tests check last hidden states, without evaluating classification, transcription or text quality. The ViT classification checkpoint lacks pooler weights. That randomly initialized output is excluded from the comparison and gradient objective.

| Checkpoint | Key | Graph replay | Compiled attention | Gradient |
| --- | --- | ---: | ---: | ---: |
| ModernBERT-base | modern | 3.39e-5 | 1.94e-5 | 6.76e-6 |
| GTE ModernBERT-base | gte | 1.26e-5 | 6.12e-6 | 8.03e-6 |
| ViT-base-patch16-224-in21k | vision | 6.38e-6 | 2.89e-6 | 6.11e-6 |
| Whisper-tiny.en | audio | 2.73e-6 | 2.38e-6 | 3.04e-6 |
| Granite 4.0 350M | granite | 6.10e-6 | 2.02e-6 | 5.69e-7 |
| ViT-base-patch16-224 · **held out** | image | 2.27e-6 | 1.63e-6 | 4.80e-5 |
| Whisper-base.en · **held out** | sound | 1.64e-6 | 1.59e-6 | 1.77e-5 |
| Nomic ModernBERT Embed Base · **held out** | embed | 1.42e-5 | 7.64e-6 | 3.11e-6 |

## Attention

The [forward comparison](attention_models.py) requests `flash_attention_2` and checks the compiled backend and layer call counts. One of the original five checkpoints passed before the changes. The packed rotary encoder registry was missing on two. Whisper used unsupported integer mask metadata. Granite supplied a complete four-dimensional bias.

All eight now pass with both source and dynamic placement on **Transformers 4.57.3**. The tests counted 592 compiled attention calls across two inputs and both placements. The graph column above uses SDPA capture on both PyTorch builds. The 5.25.1 runs do not exercise the FlashAttention redirect.

The [backward comparison](attention_training.py) computes a deterministic linear objective over the last hidden state in training mode, using zero attention dropout. All 16 placement runs passed with 296 compiled backward calls. We require identical sets of gradient-bearing parameters and compare the combined gradient with FP64 norm accumulation. The forward limit is 1e-4 and the aggregate gradient limit is 5e-4. These results cover first derivatives, without optimizer steps, higher-order gradients or a convergence claim.

The [operator tests](../../tests/test_attention_transfer.py) also check packed and ragged gradients, softcap and additive bias ordering, int64 mask range checks, left-padded dense and paged caches, and appends crossing physical pages. See [all model measurements](../../evidence/field/attention-transfer.json) and the [supported contracts](../../COMPATIBILITY.md#flashattention-inference).

## Regression checks

Both the checkout and the installed wheel ran 848 tests on PyTorch 2.9.1, with 847 passes and one skip. The 2.14 native stream handoff test passed separately. The [fixed compatibility suites](../../evidence/field/replay-validation.json) passed all 400 cases using seed 8652311. This regression suite is separate from the 200-case milestones in the [checklist](../../CHECKLIST.md#partial-items).

## Reproduce

From a trusted checkout on a supported Mac, use one of the two software combinations above and install the compiler extra. The exact graph builds are pinned in [graph.py](../../metalport/graph.py). Download only the checkpoint keys you need. The first command below fetches two.

```sh
python -m benchmarks.field.transfer_weights .cache/transfer small sound
mkdir -p outputs/transfer
export PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1
python -m benchmarks.field.decoder_replay outputs/transfer/small.json .cache/transfer/small --prompts 8 --tokens 64
METALPORT_MPS_GRAPH=1 python -m metalport run --compiler \
  --report outputs/transfer/cli.json benchmarks/field/cuda_decoder.py .cache/transfer/small
python -m benchmarks.field.attention_models outputs/transfer/graph.json .cache/transfer sound --modes graph
```

For FlashAttention comparisons on Transformers 4.57.3, run

```sh
python -m benchmarks.field.attention_models outputs/transfer/forward.json .cache/transfer sound --modes source,dynamic
python -m benchmarks.field.attention_training outputs/transfer/backward.json .cache/transfer sound
```

Replace `sound` with any space-separated list of downloaded backbone keys. The decoder runner accepts one folder at a time. For lower precision add `--prompts 2 --tokens 16 --dtype float16` or use `bfloat16`. A failed numerical test exits nonzero after writing the report. CLI reports require a fresh destination.

For the fixed suite, prepare the [pinned fixtures](../compatibility/README.md) first.

```sh
python -m unittest discover -s tests
python -m benchmarks.compatibility.run outputs/transfer/compatibility.json --seed 8652311
```
