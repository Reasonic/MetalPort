# Decoder replay and attention on Apple M5

**Eight decoders produced exactly the same FP32 logits and cache tensors as eager MPS.** All 8,192 next-token choices matched. The new replay option keeps PyTorch's operator order. The original MPSGraph backend remains the default for graph capture.

[Decoder results](../../evidence/field/ordered-replay.json) · [Backbones, attention and gradients](../../evidence/field/ordered-attention.json) · [Pinned models](transfer-lock.json) · [Earlier MPSGraph results](TRANSFER.md)

## What changed

The earlier [MPSGraph test](TRANSFER.md#numerical-limits) matched greedy choices but missed the FP32 logit tolerance on four Pythia-410M prompts. Some reduced-precision runs also diverged. The new `aten` option builds a fixed PyTorch operator graph from a single capture. It runs the ATen operators on MPS without calling the Python model again. The optimizing graph executor changed the first low-precision DistilGPT2 projection at `addmm`. Disabling those rewrites during replay restored equality.

This is a correctness option. It can allocate intermediates on replay and copies computed results into stable output buffers. The native MPSGraph path uses different allocations and arithmetic. Both validate storage, indices and supported mask branches before replay. The checks can synchronize with the host. No speedup is inferred from the runs here.

### Use it

For an existing trusted CUDA graph script, set both switches.

```sh
PYTORCH_ENABLE_MPS_FALLBACK=0 METALPORT_MPS_GRAPH=1 METALPORT_GRAPH_BACKEND=aten \
  python -m metalport run --compiler --report graph.json my_script.py
```

For a Python application, bind the same tensors once. Update their values in place between calls. Read the result after replay.

```python
import torch
from metalport.graph import capture_with_backend

with torch.inference_mode():
    x = torch.zeros(3, 8, device="mps")
    g, y = capture_with_backend("aten", lambda a: a.sin().square(), x)
    x.uniform_()
    g.replay()
    assert torch.equal(y, x.sin().square())
    g.reset()
```

Each shape requires its own fixed capture. For bounded changes in batch or sequence length, see [dynamic replay](DYNAMIC.md). The ATen path uses PyTorch's internal graph executor. We exercised two specific builds below. The [graph tests](../../tests/test_graph_aten.py) cover mutable buffers, split views, changing gather indices, position IDs derived from masks, invalid indices before writes, and FP32 uniform and normal draws. The default generator advances only on a successful preflight. A seeded graph has a private MPS generator. ATen uses PyTorch's allocator and does not use the MPSGraph scratch pool.

## Decoder checks

The panel includes Pythia-160M and 410M deduped, SmolLM-135M-Instruct, SmolLM2-135M and 360M Instruct, Qwen2.5-Coder-0.5B-Instruct, Qwen3-0.6B and DistilGPT2. Each pair started with matching prefills. Only the one-token step was captured, including the entire decoder, attention, static KV writes and LM head. Inputs followed the eager token history. We compared every logit vector, the final full caches, untouched cache regions, storage addresses and rejection of an invalid token before cache mutation. Passing requires finite values, `torch.equal` for logits and caches, and identical greedy choices.

| Computation | Passing prompt runs | Steps per prompt |
| --- | ---: | ---: |
| FP32 | 128/128 | 64 |
| BF16 | 32/32 | 16 |
| FP16 | 31/32 | 16 |
| FP16 with FP32 attention on both sides | 32/32 | 16 |

The reduced-precision rows use two prompts per checkpoint per build. On PyTorch 2.9.1 the first Pythia-160M prompt produced nonfinite logits in **both** ordinary FP16 executions at step eight. A separate eager trace found 64 NaNs in one attention head before the output projection. That run counts as a failure.

For models sensitive to low-precision attention, enter `with metalport.sdpa_layout.fp32_sdpa():` after importing the module, inside `torch.inference_mode()` around prefill, capture and eager inference. This widens FP16 or BF16 query, key, value and floating masks just for MPS SDPA, then restores the output dtype. It preserves boolean masks and leaves weights and caches in their original dtype. Autocast and dropout are excluded. Replay retains the casts. It costs extra memory and changes the arithmetic. The final row compares against eager MPS using the same policy. In a longer Pythia-160M check using this policy, all 1,024 steps matched across eight prompts and both builds. The original FP16 result stays in the table.

The [CUDA-style script](cuda_decoder.py) also passed 32 positions each for DistilGPT2 and SmolLM2-360M on each build, with zero maximum relative logit error. The main table uses the Python capture API.

## Eight new checkpoints

These eight checkpoints were absent from the previous transfer panel. We used upstream Transformers classes and local safetensors, with remote code disabled. The tests requested the CUDA FlashAttention 2 interface. Those models also have native SDPA paths, which served as controls. They are not eight CUDA-only repositories. DINOv2-Base stayed out of development until the first packaged test. The other fixtures contributed to development or debugging. Later reruns measure regression coverage.

| Checkpoint | Key | Attention dropout during training |
| --- | --- | --- |
| BERT base uncased | bert | Yes |
| RoBERTa base | roberta | Yes |
| DistilBERT base uncased | distil | Yes |
| DistilGPT2 | gpt | Yes |
| DINOv2 Small | dino | No |
| DINOv2 Base | dino2 | No |
| Whisper base multilingual | wi | No |
| SmolLM2-135M-Instruct | s135 | No |

- **Backbone replay** passed 256/256 calls with exact FP32 outputs. We ran the eight new checkpoints and the [previous eight](TRANSFER.md#backbone-replay), two shapes each, four replays per shape and two builds. We changed tokens, masks, pixel values or acoustic features between calls.
- **Compiled attention** passed all 32 checkpoint, placement and build combinations. The model built its own SDPA mask. MetalPort routed the SDPA calls to its compiled kernel and checked the call count. This covered padded rows in DistilGPT2 and models with no public FlashAttention backend. The maximum relative output error was 1.92e-5 against the 1e-4 limit.
- **Training** passed all 32 combinations. We reset the RNG before each forward pass and compared all parameter gradients for the same scalar probe. Four models used nonzero attention dropout. Forward relative error was zero and the worst aggregate gradient error was 1.12e-7 against the 5e-4 limit. The metric divides the norm of all gradient differences by the norm of all reference gradients. Splitting the scale across Q and K using its square root improved agreement. Higher-order checks use [smaller FP64 references](../../tests/test_attention_math.py), including a masked FlexAttention modifier, causal grouped attention, empty rows, dropout and softcapping.

Use `METALPORT_HF_SDPA=1` with the compiler and a local project root to select the scoped SDPA route on the tested Transformers versions. For training, use `with use_compiler(), training.enable(root=project, attention_math=True):` with `from metalport import training` and `from metalport.compiler import use_compiler`. This opt-in path uses differentiable MPS operations and materializes bounded scores. The score limit is 2²⁴ elements with dropout and 2²⁵ without it. Expanded key and value elements together are limited to 2²⁶. The ordinary fused path keeps its existing first-derivative and dropout restrictions.

### CUDA-only wrapper

We also loaded the pinned, unchanged [FlashAttention 2.8.3 MHA module](https://github.com/Dao-AILab/flash-attention/blob/v2.8.3/flash_attn/modules/mha.py) with `use_flash_attn=True`. It asserts that packed inputs are CUDA tensors. For direct FlashAttention forwarding wrappers the compiler accepts MPS inputs at those assertions only when the runtime bindings still point to the translated functions. Other device branches, CPU checks and dtype checks remain in place.

All **52/52** component comparisons passed. We used six sets of DistilGPT2 attention projections, each with dense and unequal-length packed inputs, plus one grouped sliding-window cross-attention case. Each ran in both placement modes and in FP16 and BF16. We compared projected outputs to the upstream FP32 reference with the same rounded weights, and cross-attention to a separate masked FP32 calculation. Limits were 0.002 and 0.012 respectively by dtype. This exercises the upstream attention module with synthetic activations. Full model results are listed separately above.

## Reproduce

The runs used a 10-core Apple M5 with 32 GiB of unified memory and macOS 26.6.2. The paired versions were PyTorch 2.9.1 with Transformers 4.57.3 and PyTorch 2.14.0 with Transformers 5.25.1. Use a separate environment per pair, install MetalPort with its compiler dependencies, Transformers, safetensors, einops and the model processors. Run from the checkout. The evidence records per-build runtime fingerprints. The runs overlapped on one GPU, so timings are omitted. The source tree and installed wheel each ran 861 tests on PyTorch 2.9.1 with 860 passes and one native stream skip. All 23 graph tests passed on PyTorch 2.14.0. The [compatibility benchmark](../compatibility/README.md) passed 400/400 cases with seed 8652311.

```sh
export PYTORCH_ENABLE_MPS_FALLBACK=0
export METALPORT_HF_SDPA=1
root=.cache/replay
new="dino2 distil gpt bert roberta dino wi s135"
old="vision image audio sound granite modern gte embed"
decoders="pythia gpt neo smol s135 small coder qwen3"
python -m benchmarks.field.transfer_weights "$root" $new $old $decoders
python -m benchmarks.field.attention_models inference.json "$root" $new --modes source,dynamic,aten
python -m benchmarks.field.attention_models backbones.json "$root" $old --modes aten
python -m benchmarks.field.attention_training training.json "$root" $new --math
for model in $decoders
do
  python -m benchmarks.field.decoder_replay "$model.json" "$root/$model" --backend aten --tokens 64 --prompts 8
  for dtype in float16 bfloat16
  do
    python -m benchmarks.field.decoder_replay "$model-$dtype.json" "$root/$model" --backend aten --tokens 16 --prompts 2 --dtype "$dtype"
  done
  python -m benchmarks.field.decoder_replay "$model-wide.json" "$root/$model" --backend aten --tokens 16 --prompts 2 --dtype float16 --fp32-sdpa
done
python -m benchmarks.field.decoder_replay neo-long.json "$root/neo" --backend aten --tokens 64 --prompts 8 --dtype float16 --fp32-sdpa
```

Use Bash for list expansion. Run each environment in a separate results directory or rename the reports between runs. The FP16 failure above returns a nonzero status after writing its report. Run the upstream component check in the PyTorch 2.9.1 environment. Review the two upstream files before executing them. The runner checks both digests.

```sh
url=https://raw.githubusercontent.com/Dao-AILab/flash-attention/v2.8.3/flash_attn
mkdir -p "$root/upstream/flash_attn/utils"
curl -fsSL "$url/modules/mha.py" -o "$root/upstream/mha.py"
curl -fsSL "$url/utils/distributed.py" -o "$root/upstream/flash_attn/utils/distributed.py"
python -m benchmarks.field.upstream_mha mha.json "$root"
```

## Still open

U11-C still needs general device command capture, asynchronous multi-stream dependencies, stateful dynamic shapes and arbitrary generators. U07-C still needs arbitrary fused code, undocumented rotary and KV layouts, and broader backward coverage. The training tests cover a seeded step per model. They do not establish training convergence, visual quality, CUDA RNG equivalence or a GPU speed comparison.
