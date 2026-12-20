# Native graph replay on Apple silicon

See [guarded callables, transactions and queue handoff](MIXED_REPLAY.md#guarded-callable-capture) for the separate inference paths added later.

MetalPort can capture a fixed-shape inference graph from a CUDA-style Python script and replay it with Apple's MPSGraph runtime. It binds the original Metal buffers, compiles one executable and runs that executable again when inputs change. Output addresses stay fixed. Replay waits for PyTorch to finish pending work and uses a separate Metal command queue. This is a correctness experiment. We have no evidence of a speedup over eager PyTorch.

For a second backend that preserves PyTorch operator order, see [ordered ATen replay](ORDERED.md). It achieved exact FP32 logits and caches across eight decoders on two tested builds. The rest of this page describes the original MPSGraph path.

## Try it

Use a trusted checkout with recent Xcode Command Line Tools and a macOS 15 or newer SDK. The bridge builds its [Objective-C++ source](../../metalport/graph.mm) locally. It accepts only the two tested PyTorch revisions listed in [graph.py](../../metalport/graph.py) because it relies on how those builds store MPS buffers. The tests used Apple M5, macOS 26.6.2, PyTorch 2.9.1 and 2.14.0.

Save the following example as `graph_demo.py`.

```python
import torch

x = torch.ones((2, 3), device="cuda")
state = torch.zeros_like(x)
g = torch.cuda.CUDAGraph()
with torch.no_grad():
    with torch.cuda.graph(g):
        state.add_(x)
        out = state * x
    assert state.sum().item() == 0
    for step in range(1, 4):
        x.fill_(step)
        g.replay()
        print(out[0, 0].item())
```

```sh
python -m pip install '.[compiler]'
PYTORCH_ENABLE_MPS_FALLBACK=0 METALPORT_MPS_GRAPH=1 \
  python -m metalport run --compiler --report graph.json graph_demo.py
```

The output values should be 1, 6 and 18. The report should include `cuda_graph/graph`. The older `cuda_graph/eager` route selects a matching upstream branch and is measured separately. Without the environment variable the graph bridge stays off.

## What works

The CLI selects the extended inference recorder when you enable both compiler mode and the graph flag. See the [full decoder and attention results](TRANSFER.md). Direct callers can use the same recorder with `graph(g, extended=True)` or `capture`. The original `graph(g)` API still has its narrower operation list.

```python
import torch
from metalport.graph import capture

with torch.inference_mode():
    x = torch.ones((2, 8), device="mps")
    w = torch.randn((8, 8), device="mps")
    g, y = capture(lambda: torch.nn.functional.layer_norm(x @ w, (8,)))
    x.normal_()
    g.replay()
    print(y[0])
    g.reset()
```

Read the result **only after replay**. Each replay overwrites the same output buffers. Clone a result before the next call to keep it. The callable runs once and must return a computed tensor or a flat list or tuple of computed tensors. Use ordinary local temporaries. Only returned results and writes to external buffers survive intermediate elimination. Use the context manager when a script needs access to all intermediate results.

- Keep input and parameter allocations alive with fixed shape, dtype and storage on a single thread. Change values in place. External bindings require full, contiguous MPS storage. The recorder handles selected internal views, broadcasts and slices. Unsupported aliases, storage changes and out-of-bounds token or cache positions fail closed.
- Extended capture handles token embeddings, selected rotary calculations, linear and convolution layers, gated activations, LayerNorm, RMSNorm and bounded 4D SDPA with GQA, additive or Boolean masks and single-slot static KV updates. Range-derived constants are fixed at capture. Selected all-equal mask branches are checked before replay. A branch change requires recapture. Arbitrary Python decisions, side effects and changes to Python variables do not replay.
- `torch.cuda.graph_pool_handle()` and `g.pool()` share a serial Metal queue and scratch buffers for staged state updates. Manual `capture_begin()` and `capture_end()` are supported. Pair them even on failure. Prefer a context manager. The native PyTorch 2.14 stream test covers event ordering into and out of replay. Execution is synchronous. It does not establish asynchronous overlap or CUDA allocator equivalence.
- FP32 `rand`, `rand_like`, `randn` and `randn_like` use MPSGraph Philox state. Unseeded replay takes a seed from the MPS generator. With `g.manual_seed(123)` each replay advances a private sequence, and reseeding restarts it. This does not promise identical CUDA random numbers or support arbitrary generator objects.
- Use FP32 for the full decoders on this MPSGraph path. For supported Transformers decoders, the separate [BF16 replay API](BF16_REPLAY.md#try-it) aligns batched cache updates with full-prefix inference. The [mixed precision probes](TRANSFER.md#numerical-limits) found drift, including different greedy choices. The narrower layer-only results below do not establish whole-model parity. Training capture, arbitrary device commands and unrestricted dynamic graphs remain open.

## What we measured

The first [12,288 replays](../../evidence/field/graph-replay.json) used the gate, up and down projection weights from the first Qwen2.5 and Qwen3 layers, FP16 and FP32, and six sequence lengths from 1 to 256. Inputs came from different windows of normalized embedding rows. Every replay preserved the addresses, copied the expected state exactly and met the numerical limits. The largest relative errors were 0.000660 for FP16 and 0.000000188 for FP32. The layer outputs differed in low bits from eager PyTorch.

The [module benchmark](graph_layers.py) uses the original Transformers feed-forward classes with three-dimensional inputs. The default synthetic input uses normalized embedding rows. For Qwen, `--recorded` collects the actual inputs to each layer during a local, 512-token FP32 Transformers forward pass on the CPU. The test then loads each feed-forward layer separately on MPS. Each replay checks both the branch output and the output after adding the previous input. The relative norm error limits are 0.00005 for FP32, 0.002 for FP16 and 0.012 for BF16. These tests do not cover an entire decoder, token generation or KV cache replay.

The [installed builds](../../evidence/field/installed.json) each passed **119,808 replays** using inputs recorded from 24 Qwen2.5 layers and 28 Qwen3 layers. Another **140,544 replays** per build passed with synthetic inputs across SmolLM2-135M, Tiny-LLM, Pythia-14M, Pythia-31M and Gemma 3. We used 256 replays per layer, shape and dtype, with 1, 17 and 128 rows. These runs preceded the SiLU rounding change described below.

**Known FP16 overflow.** For Qwen3 layer 27, the synthetic inputs produced nonfinite values in 25 of 1,536 FP16 trials per PyTorch build. Both the replay and eager result were nonfinite at the first failing input for each size. All three FP16 configurations failed the check. Run the module benchmark on Qwen3 with `--start-layer 27 --count 512` to reproduce this. The benchmark reports nonfinite replays separately and returns a failure exit code. Switching to recorded inputs measures a different workload.

The [attention benchmark](graph_attention.py) passed **36,864 replays per PyTorch build**. Each graph applies RMSNorm followed by dense or causal attention. We varied the weights, inputs and magnitudes, using six shapes across three precisions. The CPU reference uses explicit FP64 math with a cast at the normalization output. See [per-shape errors](../../evidence/field/installed.json) for both builds.

```sh
export PYTORCH_ENABLE_MPS_FALLBACK=0
mkdir -p outputs/graphs
python -m benchmarks.field.graphs outputs/graphs/first.json \
  .cache/ports/qwen/model.safetensors .cache/ports/qwen3/model.safetensors \
  --rows 1 7 17 64 127 256 --count 512
python -m benchmarks.field.graph_layers outputs/graphs/layers.json \
  .cache/ports/qwen .cache/ports/qwen3 --recorded --count 256
python -m benchmarks.field.graph_layers outputs/graphs/other.json \
  .cache/round137/SmolLM2-135M .cache/round136/Tiny-LLM \
  .cache/round136/pythia-14m .cache/round137/pythia-31m .cache/ports/gemma --count 256
python -m benchmarks.field.graph_attention outputs/graphs/attention.json \
  --seed 3288464 --count 1024
```

The weight checks require local single-file checkpoints, safetensors and, for the module test, Transformers. The Python test suite includes smaller examples without checkpoints.

## Token generation with decode-layer replay

The [generation test](graph_generate.py) ran the full Qwen2.5-0.5B and Qwen3-0.6B language models. A benchmark wrapper captures the feed-forward computation in each decoder layer for a single token. PyTorch still runs prompt processing, attention, the key/value cache and token selection. The wrapper copies each new input into a fixed buffer and returns a copy of the output. This test requires the wrapper. The general CLI does not automatically convert a decoder into this arrangement.

We compared each checkpoint to its own eager MPS control with the same dtype and software stack. There were eight fixed prompts per model, 128 greedy choices per prompt, three dtypes and two environments. We used PyTorch 2.9.1 with Transformers 4.57.3 and PyTorch 2.14.0 with Transformers 5.25.1. Generation continues for all 128 steps, including after an end token. Each variant ran 316,992 graph replays across **96 sequences**.

| SiLU implementation | Matching sequences | Sequences passing token and logit checks |
| --- | ---: | ---: |
| Multiply by sigmoid | 80/96 | 32/96 |
| Divide in FP32 | 82/96 | 32/96 |
| Divide in FP32 and preserve intermediate rounding | **96/96** | **96/96** |

During capture, the compiler could keep more precision for a later multiply than the visible activation tensor contained. The bridge now preserves the intermediate FP16 or BF16 representation with a bitcast before the next operation. The final build matched **12,288 of 12,288 choices** with zero measured relative logit error. The [per-run report](../../evidence/field/graph-generation.json) records the eager and replay token hashes, matching prefix lengths and maximum relative errors. We compare logits only while the input tokens match, including the first divergent decision. The same per-dtype error limits apply as above.

We then repeated the earlier layer tests with the rounded implementation. Each build passed 59,904 Qwen replays with recorded inputs, 70,272 replays across the other five checkpoints and 9,216 attention replays. These shorter repeats used 128 iterations per layer configuration and 256 per attention configuration. The separate Qwen3 layer 27 rerun still failed on 25 of 1,536 synthetic FP16 inputs per build. On the finite cases the measured error was zero.

Run the following with the two local model directories in each environment. Repeat prompts and model seeds are regression checks. The result applies to these generations only.

```sh
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=0
mkdir -p outputs/graphs
for model in qwen qwen3
do
  for dtype in float32 float16 bfloat16
  do
    python -m benchmarks.field.graph_generate "outputs/graphs/$model-$dtype.json" \
      ".cache/ports/$model" --dtype "$dtype" --tokens 128
  done
done
```

## Transfer to Gemma 3

We reused the wrapper with a local Gemma 3 text checkpoint and the same eight prompts, with 64 token decisions per sequence. The [transfer records](../../evidence/field/graph-generation.json) include all attempted precisions. The two environments also differ in Transformers version.

| Full feed-forward replay | PyTorch 2.9.1 | PyTorch 2.14.0 |
| --- | --- | --- |
| FP32 | 8/8 passed | 8/8 passed |
| BF16 | 3/8 token sequences matched, 0/8 passed both checks | 8/8 passed |
| FP16 | Eager control produced nonfinite logits | Eager control produced nonfinite logits |

FP16 failed on prompt zero at the first decision in both environments. We stopped before replay. The earlier PyTorch environment also showed BF16 differences in the GELU calculation. Running only the eager GELU in FP32 with `--promote-gelu` still failed the output check.

Use `--projections` in the benchmark to keep activation and gating in eager PyTorch. This captures the gate, up and down projections separately. All eight BF16 Gemma 3 sequences then passed in **both** environments with zero measured logit error. The same projection test passed for Qwen2.5 and Qwen3. In total, all 48 sequences across three checkpoints and two builds matched, covering 3,072 token decisions. Each projection has its own synchronous replay. This is a compatibility option and carries no performance claim.

```sh
for model in gemma qwen qwen3
do
  python -m benchmarks.field.graph_generate "outputs/graphs/projections-$model.json" \
    ".cache/ports/$model" --dtype bfloat16 --tokens 64 --projections
done
```

Remove `--projections` to test the entire feed-forward module. Use separate output files for each configuration.
