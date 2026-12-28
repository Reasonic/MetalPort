# MetalPort developer guide

[Quick start](README.md#get-started) · [Use your model](#bring-your-own-model) · [Compiler setup](#experimental-compiler) · [Benchmarks](#how-fast-is-it) · [Energy use](#how-much-work-per-watt-hour)

## Feature support

The [seven partially supported areas](CHECKLIST.md#partial-items) now separate working features, larger tests on one Mac and remaining limits. The [CuPy follow-up](benchmarks/cupy/RESTORED.md) covers 199 builds with caller inputs. The [extended results](benchmarks/frontier/NEXT.md) distinguish building a kernel from running a model and checking its output.

**All five [compiler benchmark targets](benchmarks/compatibility/README.md) passed on M5.** MetalPort v0.22 passed 400 of 400 cases with implicit CPU fallback disabled. The same cases passed from a built wheel with different input values. These scores cover selected programs and configurations. They do not predict whether an arbitrary model will run.

| Feature | Supported in this checkout | In progress or unavailable |
| --- | --- | --- |
| PyTorch inference | Common CUDA device calls, checkpoint loading, autocast, seeding, [25 tested scripts](#where-it-works) and [opt-in graph replay](benchmarks/field/REPLAY.md) | General training and unrestricted graph capture |
| CUDA C++ · **100/100** | Source compilation, tiled shared memory, checked in-place updates, barriers and selected atomics | General divergent scheduling, general device libraries and full FP64 |
| Triton · **100/100** | Pointwise kernels from 100 KernelBook repositories via pinned upstream exports | General JIT, asynchronous copies and unrestricted layouts |
| PyTorch extensions · **50/50** | Selected inline CUDA wrappers, [JIT extensions and typed setters](validation/round204/README.md), allocation and views | Arbitrary C++ host code, external libraries and custom build systems |
| CuPy · **50/50** | Sparse and image kernels, [generated spiking neurons](validation/round204/README.md) and their argument packers | Driver pointers, foreign streams and general binary modules |
| Attention · **100/100** | Dense and grouped heads, custom masks and biases, FP32, FP16 and BF16 | Arbitrary fused layouts, gradients and fully fused cache writes |
| Quantized inference | Selected NF4, FP4, INT8, GPTQ, AWQ, Marlin and FP8 paths, including two-token runs of [DeepSeek-V3](benchmarks/field/STREAMING.md) and [DeepSeek-R1](benchmarks/field/R1.md) | Long-form R1 reasoning and full-model agreement with CUDA |
| NVIDIA runtime | Single-device inference on MPS, [selected PTX files](benchmarks/field/PTX.md), [CUDA binaries](benchmarks/field/BINARY.md) and selected [native queue operations](COMPATIBILITY.md#native-queues-and-allocator) | TensorRT engines, arbitrary PTX or CUDA binaries, multi-GPU NCCL |

The five scored rows use the [opt-in compiler](#experimental-compiler). CUDA and extension fixtures come from generated KernelBench submissions. The CuPy and Triton tests exercise individual kernels. See [all case results](evidence/conformance/after.json) and the [compatibility guide](COMPATIBILITY.md) for exact limits.

### New model checks

[Five projects](benchmarks/transfer/README.md) that stopped on v0.21 now pass the tested inference paths in this checkout. The tests cover RWKV, Ladder, SSN, Neighborhood Attention Transformer and Pythia. A second pretrained checkpoint, SmolLM, passed with the same full-precision option. The report distinguishes trained checkpoints from small configurations with initialized weights.

## Run a GGUF language model

The MetalPort Engine is separate from the PyTorch commands in this guide. It runs GGUF models from the command line, from Python or through a local chat address. Version 0.34.0b1 is a beta.

[Install it](docs/BETA.md) · [Commands and Python API](docs/NATIVE_ENGINE.md) · [Compared with other engines](docs/INFERENCE_COMPARISONS.md)

## How fast is it?

[Same-Mac tests in v0.22](benchmarks/comparison/README.md) cover Pythia, SmolLM and YOLOv8n. All four runtimes produced identical outputs on the timed inputs.

| Workload | MetalPort on M5 | Comparison |
| --- | ---: | --- |
| [Qwen2.5-0.5B-Instruct · BF16 grouped attention](PERFORMANCE.md#dense-grouped-query-decode) | **88.69 ms** for 8 tokens | Masked native MPS 122.94 ms · same greedy tokens after a 1,024-token prefix. Source placement, cached decode only. |
| [SDXL Turbo · 512×512, one step](PERFORMANCE.md#sdxl-turbo) | **1.046 s** | Native MPS 1.045 s · mpsify 1.046 s · identical outputs on the tested input. Source placement. |
| [FastVideo FlashInfer · dense FastWan](PERFORMANCE.md#fastvideo-flashinfer-on-fastwan) | **5.853 s** | Native MPS 5.855 s · identical latents and nine 320 × 192 frames. Local backend test via a hook. |
| [HunyuanVideo 1.5 · 17 frames at 384 × 224](PERFORMANCE.md#hunyuanvideo-text-to-video) | **106.24 s** denoising | Native MPS 249.64 s · identical latents on a local Q4_K_M streaming run. Prompt encoding and decode add 68.23 s. |
| [HED · edge detection](PERFORMANCE.md#matched-hed-inference-on-mps) | **20.51 ms** | mpsify 20.48 ms · native MPS 20.52 ms · TorchDevice 20.53 ms |


## How much work per watt-hour?

**27% more interpolated frames per Wh** with Metal tuning on the M5. Power rose from 32.9 to 34.1 W, but the shorter runtime cut energy per frame by 21% after calibration.

| Workload | Outputs per Wh ↑ | Energy per output ↓ | Average power |
| --- | ---: | ---: | ---: |
| BasicVSR++ · 720p frames | **1,022** | 3.52 J | 37.3 W |
| HED · 480×320 images | **4,974** | 0.724 J | 35.2 W |
| Softmax Splatting · 584×388 frames | **484** | 7.44 J | 32.9 W |
| Same input · tuned | **613** | 5.87 J | 34.1 W |

**HED was a close match.** MetalPort processed 4,974 images/Wh, TorchDevice 4,973 and mpsify 4,971. All three produced identical output and their trial ranges overlapped.

These [separate power measurements](PERFORMANCE.md#energy-efficiency-on-apple-m5) cover the whole Mac during inference, including background activity. They exclude loading, warmup and charger losses. The NVIDIA studies above lack comparable energy readings.

## What ran on one Apple M5

**MetalPort v0.22** passed [563 regression tests from source](evidence/transfer/results.json) and [563 from the extracted wheel](evidence/transfer/comparison.json). The [compatibility checklist](CHECKLIST.md) tracks 24 verified milestones, seven partial and two blocked. It distinguishes unchanged applications from model tests that use hooks, native backends and individual operator checks.

| Result | What we measured |
| :--- | :--- |
| **13 newly supported compiler cases** | [Compiler mode](PERFORMANCE.md#compiler-extensions-on-m5) ran seven upstream Triton variants, three CUDA kernels, linked device code, a CuPy template module and an attention modifier that v0.19 rejected. |
| **32,768 keys** | [Dense and paged attention](PERFORMANCE.md#long-context-attention) matched bit for bit on the tested layouts. Across ten matched attention cases, source mode was 2.38× faster than mpsify and 2.28× faster than TorchDevice at the median. |
| **75% smaller expert cache** | [DeepSeek V3 and R1](PERFORMANCE.md#packed-experts-on-m5) used 352 MB for eight packed experts instead of 1,409 MB. The layer 3 test covers warm decode and cache replacement. The [R1 generation benchmark](benchmarks/field/R1.md) covers all 61 layers. |
| **Four Triton kernels** | [Liger softmax](PERFORMANCE.md#compiling-liger-softmax) ran unchanged in both directions. Both placements agreed with the Triton interpreter within 1.48 × 10⁻⁷ relative L2 error. |
| **156/156** | [Long-cache grouped attention](PERFORMANCE.md#dense-grouped-query-decode) passed the FP64 accuracy check in each placement. The previous adapter missed 52 cases. |
| **Two CUDA exports** | The unchanged [KernelBench GELU module](PERFORMANCE.md#kernelbench-gelu-and-siglip) ran with both allocating and caller-provided output buffers. The two paths matched exactly on seven sizes. |
| **25/25** | [Selected CUDA-dependent scripts](PERFORMANCE.md#cuda-extensions-and-block-fp8) ran unchanged in both placement modes with implicit CPU fallback disabled. |
| **17 identical frames** | [LTX-Video 2B](PERFORMANCE.md#ltx-video-text-generation) matched native MPS, mpsify and TorchDevice at 320 × 192. All five paths took about 2.68 s with the same precomputed prompt. |
| **3 functions, 4 source files** | [One CUDA extension](PERFORMANCE.md#multi-file-cuda-extension-timing) linked and ran as Metal. The largest synthetic input took 0.338 ms versus 0.553 ms for PyTorch MPS in source mode. Smaller inputs had mixed results. |
| **142.78 ms** | [StyleGAN2 at 1024×1024](PERFORMANCE.md#cuda-extensions-and-block-fp8) with two CUDA extensions replaced on the M5. Median resident forward with fixed noise. |
| **7 Triton examples** | MetalPort [translates masked vector expressions](COMPATIBILITY.md#masked-triton-kernels) and recognizes two reviewed tile programs. [Two additional multi-output kernels](PERFORMANCE.md#attention-and-multi-output-kernels) passed 60 M5 cases. The translated SwiGLU preserved Qwen’s top prediction at all 60 tested positions. |
| **23.6% less time** | [Frame interpolation](PERFORMANCE.md#tuning-frame-interpolation) fell from 222.60 to **169.98 ms** per frame after opt-in Metal calibration. The first frame took longer. |
| **3.19×** | [BigVGAN](PERFORMANCE.md#resident-speed-with-the-kernel-adapters) synthesized two seconds of audio in **83.39 ms**. A fused Metal activation made the generator 3.19× faster than the same model using standard MPS operations. |
| **19.5–22.3×** | [Faster R-CNN with Metal ROI alignment](PERFORMANCE.md#faster-r-cnn-detection) versus torchvision 0.24.1 MPS on two views of one photo. Identical boxes, scores and labels. |
| **6/6 masks** | [SAM 2.1 Tiny](PERFORMANCE.md#sam-21-image-segmentation) matched the CPU masks pixel for pixel after a short-query layout fix. On matched eager attention, all five runtimes finished within 0.7% of one another. |
| **85 ms** | [Mamba-2 130M](PERFORMANCE.md#mamba-2-generation) processed five prompt tokens and generated eight greedy tokens on M5. Both competitors stopped at the Triton import. |
| **48/48** | [Mamba 130M and 370M](PERFORMANCE.md#output-agreement) matched every greedy token from the FP32 CPU reference across three short prompts. |
| **≤0.4% gap** | With source placement, [UniMatch and Swin2SR](PERFORMANCE.md#matched-fp32-inference) stayed close to native MPS latency on optical flow, stereo depth and upscaling. |

Measured on a 10-core M5 GPU with 32 GB of unified memory and PyTorch 2.9.1. HED, speech and interpolation timings use resident models. BasicVSR++ and FastWan use specialized runners. The [full report](PERFORMANCE.md) includes startup costs, output differences, competitor results and raw trials.

## Offline demo

Use Python 3.11+ on an Apple silicon Mac with MPS support. The included demo needs no model download.

```sh
git clone https://github.com/Reasonic/MetalPort.git
cd MetalPort
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .

metalport prepare examples/compat --strict
metalport run examples/compat/inference.py --tokens 19
```

```text
mps:0 output [1, 19, 64] agrees with explicit attention
```

For the [supported CUDA source subset](COMPATIBILITY.md#restricted-cuda-source-compilation), install the optional parser with `python -m pip install '.[cuda-source]'`.

The [demo](examples/compat/inference.py) calls `.cuda()`, moves a tensor to `cuda:0` and [imports FlashAttention](examples/compat/network.py). MetalPort sends the tensors to MPS and routes the attention call through PyTorch's scaled dot-product attention. The demo checks the result against an independent CPU calculation.

<details>
<summary><strong>See exactly which calls MetalPort handled</strong></summary>

Add `--report` with a fresh filename to record the device, source locations and call counts.

```sh
metalport run --report routes.json examples/compat/inference.py --tokens 19
```

The M5 run recorded these counts in `routes.json`.

```json
{
  "tensor.cuda": 1,
  "to": 1,
  "flash_attn_func/sdpa": 1,
  "synchronize": 1
}
```

To try the same demo without Apple hardware, run `metalport run --device cpu examples/compat/inference.py --tokens 19`.

</details>

### Experimental compiler

The [opt-in compiler](COMPATIBILITY.md#experimental-compiler) translates supported CUDA C++ and upstream Triton LLVM into Metal. It also compiles custom attention score functions with Torch FX. [Three original vLLM vision kernels](PERFORMANCE.md#compiler-validation-on-m5) ran on the M5 in FP32, FP16 and BF16. The rotary outputs matched the CPU reference exactly in all nine cases.

```sh
python3 -m pip install '.[compiler,cuda-source]'
metalport run --compiler inference.py
```

For projects that import an unbuilt extension, leave the original `setup.py` and sources together under the project root. The compiler can read [CUDAExtension helpers, package mappings and local source lists](COMPATIBILITY.md#local-cuda-extension-packages) without running the build script. Try [pretrained InternImage-T and the FlowNet2 operators](validation/round138/README.md#reproduce), [Pointcept with 16 extension bindings](validation/round137/README.md#reproduce), the [Point Transformer example](validation/round135/README.md#reproduce-locally) or [PointMLP with PointNet++](validation/round136/README.md#reproduce).

For Transformers 4.57.3, keep the model's `attn_implementation="flash_attention_2"` and use inference mode. See [tested checkpoints and attention options](validation/round134/README.md#transformers) for examples with sliding windows, score caps and sink logits.

Models requesting `attn_implementation="flex_attention"` can use [score softcapping before additive bias](validation/round138/README.md#other-software-items), [causal sliding windows with cached queries](validation/round137/README.md#attention) and the [four-dimensional mask path](validation/round136/README.md#transformers-attention) in inference mode. It uses the model’s additive bias or boolean visibility. The dense mask budget limits sequence length.

Use a trusted project and an installed Clang CUDA frontend. Upstream Triton compilation additionally needs [a local compiler worker or matching exports](validation/round121/README.md).

To reuse compilations across processes, set `export METALPORT_TRITON_CACHE="$HOME/.cache/metalport/triton-3.5.1"` before launching a trusted worker. Use an absolute path in a private directory. The cache holds compiler output, which may contain project code. It stores no model tensor inputs. MetalPort checks the worker executable, direct script files, exporter, source, argument types and specialization options. Choose a fresh directory after changing indirect dependencies such as container images or compiler packages. Use `unset METALPORT_TRITON_CACHE` to disable disk reuse. This affects worker startup only. FastWan uses MLX and has a [separate prompt cache](RUNNERS.md#fastwan-video-generation).

For a Transformers 4.57.3 script that requests `flash_attention_2`, use the compiler for unpadded inference or [causal batches with left or right padding](validation/round125/README.md). If half precision changes the top token, try

```sh
metalport run --compiler --transformers-fp32 inference.py
```

This option loads supported unquantized FP16 and BF16 FlashAttention checkpoints in FP32. It roughly doubles weight storage. Without it, the requested dtype is preserved. See [the paired precision results](benchmarks/transfer/README.md#when-precision-matters). The backend temporarily registers an attention implementation and wraps Transformers dispatch during the session. Run each project in its own process.

### Pass CuPy kernel arguments explicitly

When a CUDA kernel expects a table of pointers, pass a tuple of resident arrays for that argument. MetalPort validates each member and copies successful writes back. This example uses a one-entry table on each side.

```python
import torch
import metalport
from metalport import cupy_ops as cp
from metalport.compiler import use_compiler

source = """
extern "C" __global__ void copy_row(float **dst, const float **src) {
    int i = threadIdx.x;
    dst[0][i] = src[0][i];
}
"""
with torch.inference_mode(), use_compiler(), metalport.enable("mps"):
    x = torch.arange(8, device="mps", dtype=torch.float32)
    y = torch.zeros_like(x)
    kernel = cp.RawKernel(source, "copy_row")
    kernel.compile()
    kernel((1,), (8,), ((cp.asarray(y),), (cp.asarray(x),)))
    torch.testing.assert_close(y.cpu(), x.cpu())
```

For a linear texture, use `cp.linear_texture(cp.asarray(x), normalized=False, address="clamp")` inside the same session. CUDA addresses, texture handles and missing template options cannot be inferred from the kernel string. See the [caller profiles and limits](benchmarks/cupy/RESTORED.md#caller-profiles).

### Train a custom attention layer

For a layer with a score function or mask, use the Python API with ordinary PyTorch gradient tracking. This example uses a causal window and a soft cap on each score.

```python
import torch
from metalport.compiler import compile_attention

attention = compile_attention(
    score_mod=lambda score, b, h, i, j: 2.0 * torch.tanh(score / 2.0),
    mask_mod=lambda b, h, i, j: (i >= j) & (i - j < 64),
)
q, k, v = [
    torch.randn(1, heads, 128, 64, device="mps", requires_grad=True)
    for heads in (4, 2, 2)
]
out = attention(q, k, v)
out.square().mean().backward()
print(q.grad.norm().item())
```

Keep this outside the inference runner. To load a project that imports PyTorch FlexAttention or [zero-dropout FlashAttention](benchmarks/field/TRANSFER.md#attention), combine `use_compiler()` from `metalport.compiler` with `metalport.training.enable("mps", root=...)` before importing its modules. See the [unmodified training example](tests/test_attention_grad.py) and [measured limits](validation/round133/README.md). Use the `mask=` argument for a trainable additive bias. The compiler can also differentiate an indexed FP32, FP16 or BF16 table inside the score function. Keep the table unchanged between forward and backward. To try a learned relative-position bias with the tensors above, run the following in the same Python process.

```python
bias = torch.nn.Parameter(torch.zeros(255, 4, device="mps"))
attention = compile_attention(lambda s, b, h, i, j: s + bias[j - i + 127, h])
attention(q, k, v).square().mean().backward()
print(bias.grad.norm().item())
```

Here 128 queries and keys give 255 relative positions. To include the row maximum in the loss, use `out, stats = attention(q, k, v, aux=True)`. The last axis of `stats` holds log-sum-exp followed by the maximum. [Tied maxima](benchmarks/field/DECODE.md#maximum-score-gradients) share their gradient equally. The compiler checks each table lookup before it uses the result. See the [layer tests and memory limits](benchmarks/field/DECODE.md#learned-attention-scores).

### Reuse the cache during generation

For a Transformers 4.57.x model that generates one token at a time, try

```sh
metalport run --compiler --reserve-kv inference.py
```

The Python equivalent is `use_compiler(reserve_kv=True)` around the MetalPort session. With at least 512 cached tokens, MetalPort can append 1–8 new tokens to spare space in ordinary Transformers `DynamicLayer` caches on MPS. Each layer reserves up to 256 token slots, capped at 4 MiB extra for keys and values together. This works in inference mode with matching FP32, FP16 or BF16 tensors and autocast off.

Use this only if the application treats returned keys and values as read-only. Successive views can share storage and may be noncontiguous. Leave the option off if your code edits old views or relies on independent buffers. Sliding-window subclasses and larger updates keep their original implementation. [See the chunk tests](validation/round132/README.md). [Compare three pretrained models](PERFORMANCE.md#reusing-the-key-and-value-cache).

### Pack weights for repeated generation

For FP32 models loaded from BF16 weights, try the experimental `--pack-linear` flag. MetalPort checks the local GPU before packing and [times compatible threadgroup sizes](benchmarks/community/HARDWARE.md#automatic-selection).

```sh
metalport run --compiler --reserve-kv --pack-linear --report calls.json inference.py
```

Packing also works alone with `metalport run --pack-linear inference.py`. Use the default dynamic placement. Look for `linear/prepared` and `linear/packed` in the report. The first call returns the PyTorch output while Metal checks exact weight storage and compares the first projection. The CPU reads the results in batches of up to 256 matrices before reuse. The report counts these batches under `linear/check_batch`. Later calls use approved weights and compute in FP32. This adds setup time and memory. [Compare fresh and warm timings and memory by model](PERFORMANCE.md#faster-decoding-on-m5).

For Python, use `metalport.enable("mps", pack_linear=True)`. This session uses `torch.no_grad()` to preserve version counters. Load the model inside the session or use ordinary versioned parameters created earlier. Parameters created in an explicit `torch.inference_mode()` block are skipped. The cache clears on exit. To reuse it across sessions for one fixed model, pass the same `metalport.linear_cache.LinearCache` instance as `pack_linear` on one thread.

Use fixed weights. Normal in-place PyTorch changes invalidate the packed copy. Writes through `.data` or external memory can bypass version checks and leave stale results. Skip this option for such applications. Other GPUs, training, autocast and unsupported layouts keep their existing implementation.

MetalPort can reuse a weight across 1, 2, 4 or 8 contiguous FP32 input vectors. It accepts aligned input views and ordinary contiguous FP32 parameter biases. The cache keeps one checked variant per weight, giving single-vector decoding priority. A new batch size can therefore run through PyTorch even if the weight is already cached.

For Transformers 4.57.x with the compiler and packing enabled, check the report for `compiler/decode_rotary` and `compiler/decode_norm`. MetalPort recognizes equivalent rotary and RMSNorm functions during a session. The optimized kernels handle contiguous FP32 inputs for single-token inference. Other functions and layouts continue through the model’s own implementation. The scope and tests are in the [decoder study](validation/round132/README.md).

The original FP32 weights stay in memory. The extra copy uses 12 bits per weight when possible. It preserves the sign and all BF16 mantissa bits. Groups of four with an unusual exponent read their exact values from the original tensor. If more than one group in 128 needs that extra read, look for `linear/wide_retry`. The next call can validate a 16-bit copy within the same memory budget. A failed check keeps the projection on PyTorch. For a 16-bit-only cache limited to single vectors without bias, pass `LinearCache(compact=False)`. [Read the tests and tradeoffs](validation/round131/README.md).

## Bring your own model

Install the project's dependencies and weights, then inspect it from the project root.

```sh
metalport prepare .
```

`prepare` reads the source and dependency manifests without importing the project. Review its findings before you run anything. **Only run code you trust.** The script retains your file and network permissions.

```sh
metalport run --root . scripts/infer.py --seed 108
```

Replace the path and arguments with your usual inference command. MetalPort applies changes in memory. Start with the default dynamic placement to catch calls inside dependencies. Try [`--placement source`](SPEED.md) to reduce overhead when the relevant calls are in your project files.

### Use MetalPort from Python

Use a context manager to redirect device calls for part of an application or notebook.

```python
import torch
import metalport

with metalport.enable():
    x = torch.ones(4).cuda()
    print(x.device)  # mps:0
```

For project imports, pass `root="."` and import the project inside the context. Modules already in Python’s import cache will keep their original definitions.

### Where it works

| Your project uses | MetalPort handles |
| --- | --- |
| CUDA devices and checkpoints | Common `.cuda()`, `.to()`, factory and load calls, single-device `DataParallel`, autocast and seeding |
| FlashAttention, Mamba or MMCV | Selected attention, selective scan, state update, normalization, [Mamba-2](COMPATIBILITY.md#local-precision-and-state-updates) and [MMCV detection](COMPATIBILITY.md#local-mmcv-detection-operators) signatures |
| Masked Triton vectors and xFormers attention | [Local source translation](COMPATIBILITY.md#masked-triton-kernels) and [attention routing](COMPATIBILITY.md#dense-xformers-attention) for supported imports |
| Quantized checkpoints | [NF4, FP4 and row INT8](COMPATIBILITY.md#quantized-checkpoint-subset) plus [GPTQ v1, AWQ GEMM and Marlin](COMPATIBILITY.md#packed-weight-conversion) with explicit loading. Both placements matched the [quantized nanoGPT controls](PERFORMANCE.md#quantized-nanogpt). GPTQ and AWQ passed full Qwen generation. Marlin covered projections only. |
| Block FP8 and compiled extensions | [E4M3FN and E5M2 storage and reviewed CUDA loaders](COMPATIBILITY.md#block-fp8-and-extension-loaders) for inference. The [DeepSeek-V3 tests](PERFORMANCE.md#deepseek-v3-component-results) cover linear operations, a real router and a small synthetic transformer. The [V3](benchmarks/field/STREAMING.md) and [R1](benchmarks/field/R1.md) generation tests load active weights on demand. |
| Custom CUDA, CuPy or Triton kernels | [Reviewed adapters](COMPATIBILITY.md#new-in-v015) for filtered Snake activation and Mamba operations, [stereo sampling](PERFORMANCE.md#stereo-correlation-sampling) and [CuPy adapters](COMPATIBILITY.md#local-vision-adapters) for correlation, forward warping and frame interpolation. MetalPort also handles [checked CUDA source](COMPATIBILITY.md#restricted-cuda-source-compilation), [generated PyTorch bindings](COMPATIBILITY.md#generated-tensor-bindings) and [Triton branch selection](COMPATIBILITY.md#triton-constexpr-choices) |
| NumPy float64 prompt coordinates | Opt-in `--exact-fp32-inputs` for exactly representable values. [SAM reproduced all three reference masks](PERFORMANCE.md#three-more-vision-projects) pixel for pixel. |

MetalPort targets **single-device inference**. It cannot execute arbitrary CUDA binaries or compile arbitrary Triton programs. A separate [experimental training path](COMPATIBILITY.md#experimental-training) covers a small AdamW workload. The [local rank tests](benchmarks/field/EXTENDED.md) share one device. The [experimental graph bridge](benchmarks/field/REPLAY.md) supports a subset of PyTorch inference operations. Check the [compatibility guide](COMPATIBILITY.md) for exact signatures and restrictions.

<details>
<summary><strong>Explore all 25 tested scripts and compare runtimes</strong></summary>

| Test group | Unchanged entry points |
| --- | --- |
| [First six](REAL_MODELS.md) | PWC-Net, LiteFlowNet, UnFlow, SepConv, HED, nanoGPT |
| [Stereo, restoration and text detection](PERFORMANCE.md#local-nine-project-comparison) | RAFT-Stereo, Restormer, CRAFT |
| [Speech, images and video](PERFORMANCE.md#four-additional-projects-on-the-m5) | MelGAN, Zero-DCE, RetinaFace, Robust Video Matting |
| [Detection, segmentation and upscaling](PERFORMANCE.md#three-more-vision-projects) | YOLOX, Segment Anything, SwinIR |
| [Flow, depth and super-resolution](PERFORMANCE.md#unimatch-and-swin2sr) | UniMatch GMFlow, UniMatch GMStereo, Swin2SR |
| [CUDA and Triton kernels](PERFORMANCE.md#custom-cuda-and-triton-kernels) | BigVGAN, Mamba generation with two checkpoint sizes |
| [New in v0.16](PERFORMANCE.md#vision-and-frame-interpolation) | NVIDIA MambaVision validation, Softmax Splatting interpolation |
| [First-run transfer](PERFORMANCE.md#spynet-and-attention-transfer) | SPyNet optical flow |
| [Runtime CUDA extensions](PERFORMANCE.md#cuda-extensions-and-block-fp8) | StyleGAN2 FFHQ generator |

The [v0.15 suite](PERFORMANCE.md#unchanged-script-results) covered 21 scripts. The [vision tests](PERFORMANCE.md#vision-and-frame-interpolation), [SPyNet](PERFORMANCE.md#spynet-and-attention-transfer) and [StyleGAN2](PERFORMANCE.md#cuda-extensions-and-block-fp8) add four more. MetalPort completed **25/25**, mpsify **4/25** and TorchDevice **0/25** on these specific inputs. We selected the projects and fixed failures during development. These counts do not predict success on an unseen repository. SAM alone needed the precision opt-in. Missing CuPy and Mamba imports account for several competitor failures. With the missing operators supplied, the [resident timings](PERFORMANCE.md#shared-operator-timings) were close.

</details>

## Video, upscaling and 3D

The [specialized runners](RUNNERS.md) use model-specific code and optimizations. Their measurements are separate from the automatic runner above.

| Workload | M5 result |
| --- | --- |
| [FastWan 1.3B · 10 seconds of 720p video](PERFORMANCE.md#v014-fused-normalization-and-rotary-encoding) | **19 min 11 s** with full attention and TAEHV. The MP4 matched the 19 min 26 s unfused run byte for byte. One run each. |
| [BasicVSR++ · 4× upscaling to 720p](PERFORMANCE.md#upscaling-and-3d) | **10.29 frames/s** across four 100-frame clips, up from 7.47 with the same 32.385 dB RGB PSNR. |
