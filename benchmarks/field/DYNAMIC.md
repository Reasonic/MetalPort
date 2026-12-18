# Dynamic replay and attention fusion on M5

**One graph per model and mode handled five calls with changing shapes and values.** Ten pretrained backbones passed on two PyTorch builds. All 100 ordinary dynamic replays matched eager MPS exactly. The separate fused run passed 100/100 output comparisons with a worst relative error of 0.00236%.

[Results including the first held-out run](../../evidence/field/dynamic-attention.json) · [Model revisions and SHA-256 hashes](transfer-lock.json) · [Model harness](dynamic_attention.py) · [Regression tests](../../tests/test_graph_dynamic.py)

## Try it

Use an evaluation module and declare the input dimensions that can vary. Reuse a name when two inputs must agree. Inputs are contiguous MPS tensors. The result belongs to each call, so read it directly from `replay`.

```python
import torch
from torch.export import Dim
from metalport.graph import capture_dynamic

class Attention(torch.nn.Module):
    def forward(self, q, k, v, bias):
        scores = (q @ k.transpose(-2, -1)) * 0.125
        scores = 2.0 * torch.tanh(scores / 2.0) + bias
        return scores.softmax(-1) @ v

def inputs(n):
    return tuple(torch.randn(1, 4, n, 64, device="mps") for _ in range(3)) + (
        torch.randn(1, 1, 1, n, device="mps"),
    )

with torch.inference_mode():
    model = Attention().eval()
    length = Dim("tokens", min=4, max=256)
    graph = capture_dynamic(model, inputs(19),
                            ({2: length}, {2: length}, {2: length}, {3: length}),
                            fuse_attention=True)
    for n in (4, 37, 131, 256):
        args = inputs(n)
        result = graph.replay(*args)
        torch.testing.assert_close(result, model(*args), atol=1e-5, rtol=1e-4)
    graph.reset()
```

### U11 · Dynamic replay

The [dynamic API](../../metalport/graph_dynamic.py) exports a symbolic ATen graph with `torch.export`. Replays execute the exported FX program without re-entering the original model or recapturing each length. Export guards remain active. MetalPort also checks device, dtype, rank, static axes, shared dimensions, argument identity and direct embedding indices. All 40 out-of-range batch requests were rejected before another successful replay or fused launch.

Use the [fixed capture API](ORDERED.md#use-it) for stateful KV updates, stable output addresses or CUDA-style graph scripts. Dynamic replay is a separate, synchronous opt-in for trusted, exportable inference modules. It can allocate outputs and intermediates. It requires explicit bounded dimensions, a fixed output structure and no writes to inputs or module state. Keep input aliasing, model configuration and evaluation mode consistent. Python side effects during export are outside the replay contract. Arbitrary GPU commands, data-dependent shapes and asynchronous multi-stream graphs remain open.

### U07 · Fusing a score program

The [compiler](../../metalport/compiler/fuse_attention.py) finds query-key and probability-value products in the exported graph. It follows the intermediate score expression, emits typed Metal code for its supported operations, and uses the existing split-K kernel for normalization and value accumulation. Broadcast bias and mask tensors remain live inputs with runtime strides. The compiler also recognizes grouped matrix products with flattened batch and head axes, additive ALiBi, SDPA calls and the [dense FlashAttention adapter](../../metalport/compiler/flash_export.py).

The explicit score path supports FP32, up to five broadcast inputs, arithmetic, selected nonlinear functions, comparisons, masking and last-axis softmax. It rejects unsupported score reductions and observable intermediate probabilities. A request with no supported attention region raises an error. A successful export can retain unrelated ATen operations. The model harness checks the expected number of attention sites and counts completed Metal calls. Fused execution changes floating-point reduction order.

The FlashAttention path preserves suffix alignment in the shader even when query and key lengths cross. The tests cover grouped queries, local windows, per-head slopes and softcapping. Explicit softmax on an all-negative-infinity row preserves NaNs. FlashAttention uses zero for a fully masked query. The two cases have separate tests.

Opaque CUDA extensions, arbitrary Triton programs and novel fused backward kernels still require additional lowering. This test measures numerical compatibility. It provides no latency, peak-memory or training-quality claim.

## Models and first-run results

The first six checkpoints were development fixtures. The four marked **held out** were reserved until the first wheel was built. We used unmodified Transformers implementations with local safetensors and remote model code disabled. A small wrapper selects inputs and the hidden states to compare. The model panel uses the upstream eager attention implementation to expose the score operations. These models also support execution outside CUDA. The CUDA-only attention wrapper was tested separately.

| Checkpoint | Key | Fused sites per call | Worst relative error |
| --- | --- | ---: | ---: |
| ALBERT base v2 | albert | 12 | 2.20e-5 |
| DINOv2 Small with Registers | registers | 12 | 2.28e-6 |
| T5 Small | t5 | 18 | 2.63e-6 |
| BGE Small English v1.5 | bge | 12 | 9.19e-7 |
| GPT-Neo 125M | gptneo | 12 | 1.82e-6 |
| BLOOM 560M | bloom | 24 | 4.15e-7 |
| DistilRoBERTa base · **held out** | distilro | 6 | 6.92e-7 |
| ViT base 384 · **held out** | vit384 | 12 | 4.36e-6 |
| Whisper Small English · **held out** | whsmall | 36 | 5.99e-6 |
| XLM-RoBERTa base · **held out** | xlm | 12 | 2.36e-5 |

**Seven of eight held-out model/build pairs passed on the first wheel.** PyTorch 2.9.1 lost track of a symbolic stride while constructing Whisper's packed causal mask. Disabling the fake-tensor cache during 2.9 export fixed it. The setting is restored on exit. No model code, mask or test tolerance changed. All eight pairs passed on the follow-up wheel.

The test used batches 1–3, encoder lengths 4–160 and decoder lengths 4–40. T5 varied both lengths independently. Whisper varied batch and decoder length with fixed acoustic feature geometry. Vision models varied batch with fixed resolution. Each sequence of five calls ended with new values at the original shape. We compared finite FP32 hidden states on synthetic inputs, including both encoder and decoder outputs for T5 and Whisper. ViT's missing pooler weights were initialized by Transformers and the pooler output was excluded. The fused error limit was 1e-4 for the norm of each output difference divided by the reference norm with a 1e-12 floor.

The fused model run completed **1,560 attention calls**. Separately, [upstream FlashAttention 2.8.3 MHA](upstream_mha.py) ran with its CUDA assertions and `use_flash_attn=True`. For each placement, dtype and build, one capture saw six different DistilGPT2 projection sets and six shapes spanning lengths 5–160. All 48 calls passed against the upstream FP32 control with identically rounded weights. Limits were 0.002 for FP16 and 0.012 for BF16. This component test reuses the earlier CUDA-facing module.

## Reproduce

Source and installed wheel each passed 867 tests with one version-specific skip on PyTorch 2.9.1. All 30 graph tests passed on PyTorch 2.14.0. The [compatibility suite](../compatibility/README.md) passed 400/400 with seed 8652311.

The test Mac was an Apple M5 with 10 GPU cores and 32 GiB of unified memory. Use a separate environment and output directory per version pair, PyTorch 2.9.1 with Transformers 4.57.3 and PyTorch 2.14.0 with Transformers 5.25.1. Install MetalPort and its compiler extras, Transformers, safetensors and einops. Run from the checkout in Bash.

```bash
export PYTORCH_ENABLE_MPS_FALLBACK=0
root=.cache/replay
models="albert registers t5 bge gptneo bloom distilro vit384 whsmall xlm"
python -m benchmarks.field.transfer_weights "$root" $models gpt
python -m benchmarks.field.dynamic_attention dynamic.json "$root" $models
```

For the additional upstream module check, fetch and review the two pinned [FlashAttention files](ORDERED.md#reproduce). The harness verifies their hashes before loading them.

```bash
python -m benchmarks.field.upstream_mha flash.json "$root" --dynamic
```
