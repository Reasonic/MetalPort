# MetalPort

Run supported CUDA-dependent PyTorch inference scripts on Apple silicon without editing their source. MetalPort redirects common device requests to MPS and replaces selected CUDA operations with PyTorch or Metal implementations. The compatibility layer runs locally and requires no AI service.

[Getting started](COMPATIBILITY.md) · [Performance report](PERFORMANCE.md) · [Compare alternatives](PERFORMANCE.md#comparison-with-other-projects) · [Model results](REAL_MODELS.md) · [Specialized runners](RUNNERS.md) · [Contributing](CONTRIBUTING.md)

## MetalPort v0.15 on Apple M5

MetalPort ran **21 unchanged entry points** in both placement modes on the M5. Twenty ran without a precision opt-in. Segment Anything required exactly representable prompt coordinates. The pinned mpsify and TorchDevice versions completed 4/21 and 0/21 in this strict suite. Each encountered four missing CuPy imports. These results cover specific scripts and inputs. Arbitrary CUDA extensions and Triton programs still need an adapter.

- **[Custom CUDA and Triton kernels](PERFORMANCE.md#custom-cuda-and-triton-kernels)** — BigVGAN synthesized two seconds of audio in 83.4 ms with the fused Metal activation, 3.19× faster than the portable MPS forward. Both Mamba sizes matched all 48 greedy token IDs from the CPU controls across three prompts.
- **[Motion and restoration](PERFORMANCE.md#unimatch-and-swin2sr)** — MetalPort source placement stayed within 0.4% of native MPS latency on both UniMatch demos and Swin2SR. The optional [factory placement helper](SPEED.md#local-experiment-with-temporary-tensors) reduced SwinIR latency by 5.4% on a held-out input.
- **[Detection and segmentation](PERFORMANCE.md#three-more-vision-projects)** — YOLOX and SwinIR ran unchanged. SAM reproduced all three CPU masks pixel for pixel with `--exact-fp32-inputs`.
- **[Audio, imaging and video](PERFORMANCE.md#four-additional-projects-on-the-m5)** — MelGAN, Zero-DCE and Robust Video Matting ran on v0.14. A checkpoint-loading fix in v0.15 added RetinaFace.

## Earlier comparisons

The [nine-project comparison](PERFORMANCE.md#local-nine-project-comparison) covers the same six demos plus RAFT-Stereo, Restormer and CRAFT. The v0.13 wheel completed eight. Single-device DataParallel support brought that to nine in both placement modes. CRAFT required isolated legacy torchvision components for every runtime. The two modes reproduced every output hash from the original six on MPS. Other runtimes matched some resident network speeds even when their unchanged scripts failed. These are local findings for specific pinned scripts.

In [local optimization tests](PERFORMANCE.md#local-optimization-experiments), a revised Metal kernel reduced median denoising by 6.6% on short clips. All nine comparisons matched the reference latents and RGB frames exactly. One 81-frame run also reproduced the exact MP4. The kernel passed the 720p check and is enabled on the validated M5 configuration. Approximate attention and frame reduction changed visible details.

## Support and performance on Apple M5

**Six pretrained demos ran unchanged on the M5 GPU.** Both v0.13 placement modes passed PWC-Net, LiteFlowNet, UnFlow, SepConv, HED and nanoGPT with implicit CPU fallback disabled. MetalPort replaces four reviewed CuPy extensions. The [validation report](REAL_MODELS.md) covers the tested inputs, GPU placement and differences from CPU output.

| Workload | Measured result | Execution path |
| --- | --- | --- |
| HED edge detection, 480×320 | **20.51 ms** per FP32 forward with source placement vs 20.52 ms native MPS. Identical output | Automatic runner, resident model |
| SepConv, 51×51 filter | **60.60 ms** vs 738.26 ms for tiled PyTorch MPS on one input signature | Opt-in Metal operator after calibration |
| FastWan 1.3B, 81 frames at 832×480 | **88.46 s** median vs 120.30 s for FastMetal-QAD. Different checkpoints produced visibly different clips | Specialized runners, full attention and TAEHV, three runs each |
| nanoGPT, one-token forward | **0.2%** median overhead vs native CPU with source placement, down from 15.8% with default dynamic placement | Automatic runner, v0.13 |
| Mamba-130M, 128-token prefill | **5.17×** faster than eager MPS, from 86.25 to 16.68 ms | Specialized runner with fused Metal recurrence and final-token projection |
| BasicVSR++, 4× upscaling to 720p | **10.29 frames/s** vs 7.47 for the previous prototype, both at 32.385 dB RGB PSNR | Specialized runner, four 100-frame REDS4 clips |
| FastWan 1.3B, 10 seconds of 720p video at 16 fps | **19 min 11 s** vs 19 min 26 s with fusion disabled. [Identical MP4](PERFORMANCE.md#v014-fused-normalization-and-rotary-encoding), one run each | Specialized MLX runner with full attention and the lightweight TAEHV decoder |

Version 0.14 enables fused RMS normalization and rotary encoding by default for the [tested FastWan configuration](RUNNERS.md#fastwan-video-generation). The specialized runners use model-specific optimizations. Their timings are separate from the automatic runner's overhead. See the [full performance report](PERFORMANCE.md) for baselines, accuracy checks, raw measurements and reproduction steps.

## Try it

Use Python 3.11 or newer. For GPU execution, use native arm64 Python on a Mac with MPS support. The CPU example also works without Apple hardware.

```sh
git clone https://github.com/Reasonic/MetalPort.git
cd MetalPort
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
metalport prepare examples/compat --strict
metalport run --device cpu examples/compat/inference.py --tokens 19
```

The example checks its output against an independent attention calculation. To target the Mac GPU, run it without `--device cpu`.

```sh
metalport run --report routes.json examples/compat/inference.py --tokens 19
```

[Version 0.13](SPEED.md) adds opt-in source placement for lower CPU overhead and experimental Metal kernel selection. The default placement policy remains dynamic.

## Try your own project

Install the model's dependencies and weights, then run these commands from its project directory. Replace the script name and arguments with your normal inference command.

```sh
metalport prepare .
metalport run --root . scripts/infer.py --seed 108
```

`prepare` inspects source and dependency manifests without running the project. Review warnings before continuing. `run` executes Python with your permissions. **Run only code you trust.** MetalPort applies its changes in memory. The target script retains access to files and the network.

For device placement directly in Python, use a context manager.

```python
import torch
import metalport

with metalport.enable() as run:
    model = torch.nn.Linear(4, 2).eval().cuda()
    x = torch.ones(1, 4, device="cuda")
    print(model(x), run.counts)
```

## What works

| Area | Supported scope |
| --- | --- |
| Placement | Common tensor and module CUDA calls, factories, checkpoint locations, autocast and seeding |
| Inference operators | Selected FlashAttention, Mamba selective scan and MMCV deformable convolution signatures |
| Local CuPy modules | Four reviewed implementations of optical flow correlation and adaptive separable convolution |
| Specialized examples | [FastWan video, speech, vision, language, upscaling and 3D](RUNNERS.md) |

The automatic runner targets **single-device inference**. Training, distributed execution, arbitrary CUDA binaries, unfamiliar CuPy kernels and Triton programs can require new adapters. See the [compatibility guide](COMPATIBILITY.md) for supported signatures, import boundaries and failure modes.

## License

MetalPort's original code is available under the [MIT License](LICENSE). See [third-party notices](THIRD_PARTY.md) for individual model implementations. Model weights, datasets and generated media are excluded from this repository.
