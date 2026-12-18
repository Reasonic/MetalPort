# ![MetalPort — Same script. Mac GPU.](docs/assets/metalport.svg)

**Run CUDA-dependent PyTorch models on your Mac.** Keep your inference script, including calls like `.cuda()`. MetalPort routes supported operations to your Apple silicon GPU. Everything runs locally.

```sh
metalport run inference.py
```

[Get Started](#get-started) · [Benchmark your Mac](#benchmark-your-mac) · [Use your own model](#use-your-own-model) · [What works](#what-works) · [Developer guide](GUIDE.md)

## Where MetalPort beats native PyTorch MPS

We tested both paths on the same 10-core Apple M5 with 32 GB of memory. Each test used the same weights, inputs and precision. The speedups cover the timed stages below.

| Workload | Native MPS | MetalPort | Speedup |
| --- | ---: | ---: | ---: |
| [HunyuanVideo 1.5](PERFORMANCE.md#hunyuanvideo-text-to-video) · 20 denoising steps | 249.64 s | 106.24 s | **2.35×** |
| [Qwen2.5-0.5B-Instruct](PERFORMANCE.md#faster-decoding-on-m5) · 8 tokens after a 4,096-token prompt | 337.60 ms | 66.61 ms | **5.07×** |
| [Qwen3-0.6B](PERFORMANCE.md#faster-decoding-on-m5) · 8 tokens after a 2,048-token prompt | 469.67 ms | 107.62 ms | **4.36×** |

**HunyuanVideo** benefited from faster unpacking of streamed Q4_K_M weights. We ran each path once and got identical latents for 17 frames at 384 × 224. Including the shared prompt encoding and video decoding times, the three stages took **174.47 s** with MetalPort versus **317.87 s** with native MPS.

**Qwen2.5 and Qwen3** produced the same eight tokens as native MPS. We timed six warm FP32 runs per path with `--compiler --reserve-kv --pack-linear`, excluding prompt processing and initial packing. [Packing weights](GUIDE.md#pack-weights-for-repeated-generation) used 707 MiB extra for Qwen2.5 and 853 MiB for Qwen3. [Compare fresh and warm runs](PERFORMANCE.md#faster-decoding-on-m5).

[Reproduce the Qwen and HunyuanVideo tests](benchmarks/community/README.md#reproduce-the-readme-highlights)

## What else we tested

| On the same M5 | What we measured |
| --- | --- |
| **25 of 25 scripts ran unchanged** | We tested [selected vision, language and speech scripts](GUIDE.md#where-it-works) with automatic CPU fallback disabled. |
| **190 of 190 token choices matched** | [Pythia and SmolLM](benchmarks/transfer/README.md) picked the same top token as the CPU at every tested position with full precision enabled. |
| **1.05 seconds per image** | [SDXL Turbo](PERFORMANCE.md#sdxl-turbo) produced identical output with MetalPort, native PyTorch MPS and mpsify. All three took about 1.05 s on the same M5 with one step at 512 × 512. |

These are results for specific examples. To check your own project before running it, use `metalport prepare .`.

## Get Started

**Classify a photo on your Mac.** You’ll need an Apple silicon Mac and Python 3.11 or newer. We tested this example with Python 3.13.

```sh
git clone https://github.com/Reasonic/MetalPort.git
cd MetalPort
python3 -m venv .venv
source .venv/bin/activate
python -m pip install 'torch==2.9.1' 'torchvision==0.24.1' '.[vision]'
curl -fsSL https://raw.githubusercontent.com/pytorch/hub/master/images/dog.jpg -o dog.jpg
PYTORCH_ENABLE_MPS_FALLBACK=0 metalport run examples/classify/classify.py dog.jpg
```

The first run downloads [SqueezeNet](https://pytorch.org/hub/pytorch_vision_squeezenet/) weights. Look for `mps:0` to confirm the prediction ran on your Mac’s GPU. Here’s what we saw on the M5.

```text
Device mps:0
 93.01%  Samoyed
```

Replace `dog.jpg` with your own photo, [read the classifier](examples/classify/classify.py) or try the [offline demo](GUIDE.md#offline-demo).

## Benchmark your Mac

After [installing MetalPort](#get-started), run these commands from the repository root. The quick test needs no model downloads.

```sh
metalport benchmark --output my-mac.json
python benchmarks/community/compare.py my-mac.json
```

The second command shows your times next to the official results and reports how much more or less time your Mac took. **Lower is faster.** Small differences can vary between runs.

### Official Mac GPU results

The **M5 with 10 GPU cores** is the first Mac we’ve tested. Vision, feed-forward and attention times are medians of 21 warm FP32 calls through MetalPort. FastWan measures one complete 81-frame render at 480p.

| Mac GPU | Memory | Vision | Feed-forward | Dense attention | FastWan total |
| --- | ---: | ---: | ---: | ---: | ---: |
| [M5 · 10 cores](evidence/ptx/full-community.json) | 32 GB | 1.416 ms | 3.892 ms | 1.587 ms | 95.74 s |

**How fast is attention?** At 1,024 tokens, the default FP32 test ran **1.81× faster** than native MPS. The [opt-in tiled kernel](benchmarks/community/README.md#experimental-dense-attention) reached **2.59×** at 1,024 tokens and **3.21×** at 2,048. It can change rounding and image outputs. [See the accuracy checks](PERFORMANCE.md#tiled-prefill-and-fused-decoding).

For text generation, add `--decode` to test [FP16 grouped attention](benchmarks/community/README.md#cached-attention-on-apple-silicon) with 4,096 and 8,192 cached tokens. On this M5, those attention calls ran **3.37× to 15.60× faster** than native MPS. The test needs no model downloads and measures only the attention step.

For the optional video test, follow the [FastWan setup](RUNNERS.md#fastwan-video-generation) first.

```sh
python -m metalport benchmark --fastwan --output video.json
python benchmarks/community/compare.py video.json
```

**Have another Mac GPU?** Paste the generated `.md` summary into a [GitHub issue](https://github.com/Reasonic/MetalPort/issues/new) and attach the matching `.json` report. Nothing is uploaded automatically.

[Native MPS and MetalPort timings](evidence/ptx/full-community.md) · [Benchmark guide and comparison rules](benchmarks/community/README.md)

## Use your own model

In your project's Python environment, install MetalPort and your usual model dependencies. From the project root, replace the script and arguments below with yours.

```sh
python -m pip install 'git+https://github.com/Reasonic/MetalPort.git'
metalport prepare .
metalport run --root . scripts/infer.py --seed 108
```

`prepare` inspects the source without running it. Review any warnings before using `run`, which executes the project with your permissions. Only run code you trust. For notebooks and apps, see the [Python API example](GUIDE.md#use-metalport-from-python).

## What works

- **Ready for inference** · Common PyTorch CUDA device calls, checkpoint loading and selected FlashAttention, xFormers, Mamba and quantized model paths.
- **CUDA kernels** · On the same [200 new kernels from 16 projects](benchmarks/field/README.md), successful M5 builds rose from **177 to 200**. All 200 matched CPU references on the tested inputs through both MetalPort and its CuPy adapter. [Run the kernel test on your Mac](benchmarks/field/README.md#run-200-real-kernels-on-your-mac).
- **CuPy** · In the [original 200-kernel test](benchmarks/cupy/RESTORED.md), 199 build with caller inputs restored. One incomplete solver still needs edits. On a separate [PTX test](benchmarks/field/PTX.md), MetalPort ran all **400 NVIDIA-generated kernels** on the M5 using only their assembly files.
- **Experimental** · The [optional compiler](GUIDE.md#experimental-compiler) handles selected CUDA C++, PyTorch extensions, Triton and CuPy kernels. It ran [pretrained InternImage-T](validation/round138/README.md) on a photo and loaded [all 16 Pointcept operators](validation/round137/README.md#pointcept) without edits to the upstream sources. Some Triton projects need an external compiler worker. You can also [train a custom attention layer](GUIDE.md#train-a-custom-attention-layer) on MPS.
- **Graph replay** · [Seven pretrained vision models](benchmarks/field/PORTFOLIO.md) matched eager MPS exactly in all **42 replays** on two PyTorch builds. An [opt-in replay mode](benchmarks/field/ORDERED.md) matched native MPS exactly on **8,192 FP32 decoding steps** across eight models and two PyTorch builds, including logits and KV caches.
- **Dynamic shapes** · [Ten pretrained models](benchmarks/field/DYNAMIC.md) handled changing input sizes without recapture. All **100 replays** matched native MPS exactly. The optional Metal attention compiler also passed all 100 comparisons within tolerance.
- **Attention** · [Eight more pretrained models](benchmarks/field/ORDERED.md#eight-new-checkpoints) passed output and gradient checks across text, vision and speech. Four used attention dropout during training. See the [first eight models](benchmarks/field/TRANSFER.md#attention) for earlier results.
- **Still in progress** · Arbitrary custom kernels, general training and distributed inference. [CUDA binary support](benchmarks/field/BINARY.md) is early. All 400 test kernels ran with embedded PTX. Only 21 ran from machine code alone. TensorRT engines and NCCL remain unsupported.

[What works and what’s in progress](CHECKLIST.md#partial-items) · [Extended compatibility tests](benchmarks/frontier/NEXT.md) · [Tested models and kernels](validation/round134/README.md) · [Feature matrix](GUIDE.md#feature-support) · [Open work](CHECKLIST.md) · [API coverage](COMPATIBILITY.md) · [400 compiler checks](benchmarks/compatibility/README.md)

## Explore the results

- [Upscale video](RUNNERS.md) with BasicVSR++ at **10.29 frames/s** for 4× upscaling to 720p.
- [Generate video](RUNNERS.md) with FastWan. A **10-second clip at 720p** took **19 min 11 s**.

The video examples use dedicated runners. See [what it took to run five new projects](benchmarks/transfer/README.md) without editing their source.

[Same-Mac tests with native PyTorch, mpsify and TorchDevice](benchmarks/comparison/README.md) · [Full measurements](PERFORMANCE.md)

## Contribute

Found a script that still needs CUDA? [Open an issue](https://github.com/Reasonic/MetalPort/issues) with the upstream revision, your Mac and PyTorch versions, and the smallest example that reproduces the failure. Remove private paths and credentials first. See the [contributing guide](CONTRIBUTING.md) for tests and adapter guidelines.

MetalPort's original code is [MIT licensed](LICENSE). [Third-party notices](THIRD_PARTY.md) cover individual model implementations. Weights, datasets and generated media are excluded from the repository.
