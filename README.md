# ![MetalPort — Same script. Mac GPU.](docs/assets/metalport.svg)

**Run CUDA-dependent PyTorch models on your Mac.** Keep your inference script, including calls like `.cuda()`. MetalPort routes supported operations to your Apple silicon GPU. Everything runs locally.

```sh
metalport run inference.py
```

[Get Started](#get-started) · [Local language models](#keep-a-local-model-ready) · [Benchmark your Mac](#benchmark-your-mac) · [Use your own model](#use-your-own-model) · [What works](#what-works) · [Developer guide](GUIDE.md)

## Where MetalPort beats native PyTorch MPS

We tested both paths on the same 10-core Apple M5 with 32 GB of memory. Each test used the same weights, inputs and precision. These are earlier model studies. See the [current M5 benchmarks](#official-mac-gpu-results) for results on two PyTorch versions.

| Workload | Native MPS | MetalPort | Speedup |
| --- | ---: | ---: | ---: |
| [HunyuanVideo 1.5](PERFORMANCE.md#hunyuanvideo-text-to-video) · 20 denoising steps | 249.64 s | 106.24 s | **2.35×** |
| [Qwen2.5-0.5B-Instruct](PERFORMANCE.md#faster-decoding-on-m5) · 8 tokens after a 4,096-token prompt | 337.60 ms | 66.61 ms | **5.07×** |
| [Qwen3-0.6B](PERFORMANCE.md#faster-decoding-on-m5) · 8 tokens after a 2,048-token prompt | 469.67 ms | 107.62 ms | **4.36×** |

**HunyuanVideo** benefited from faster unpacking of streamed Q4_K_M weights. We ran each path once and got identical latents for 17 frames at 384 × 224. Including the shared prompt encoding and video decoding times, the three stages took **174.47 s** with MetalPort versus **317.87 s** with native MPS.

**Qwen2.5 and Qwen3** produced the same eight tokens as native MPS. We timed six warm FP32 runs per path with `--compiler --reserve-kv --pack-linear`, excluding prompt processing and initial packing. [Packing weights](GUIDE.md#pack-weights-for-repeated-generation) used 707 MiB extra for Qwen2.5 and 853 MiB for Qwen3. [Compare fresh and warm runs](PERFORMANCE.md#faster-decoding-on-m5).

[Reproduce the Qwen and HunyuanVideo tests](benchmarks/community/README.md#reproduce-the-readme-highlights)

## Qwen4-35B-A3B on a 32 GB MacBook Pro

**About twice as fast at reading long prompts.** On a 10-core M5, MetalPort’s optional GGUF backend cut the wait for the first token from **76 to 38 seconds** on 32K tokens of source code. Once the answer started, both builds generated about 35 tokens/s.

| Fresh prompt | Stock llama.cpp | MetalPort GGUF | Prompt speedup | First token, stock → optimized |
| --- | ---: | ---: | ---: | ---: |
| 16K · Order analysis | 450 tokens/s | **886 tokens/s** | **1.97×** | 36.4 → 18.5 s |
| 32K · Source code | 432 tokens/s | **860 tokens/s** | **1.99×** | 75.9 → 38.1 s |

Both builds used the same llama.cpp b13044 server, UD-IQ4_XS weights, prompts and batch settings. Only the Metal library changed. All 192 generated tokens matched stock on every request. These are medians of three runs per prompt with no prompt reuse. This backend runs separately from PyTorch.

[Build and run Qwen4](docs/QWEN4_METALPORT.md) · [Reproduce the comparison](docs/QWEN4_METALPORT.md#run-the-paired-benchmark) · [Full results](docs/QWEN4_METALPORT.md#results-on-m5) · [Where inference spends time](docs/INFERENCE_BOTTLENECKS.md)

## Keep a local model ready

**The MetalPort Engine is in beta (0.34.0b1).** It runs a GGUF model on your Mac, streams replies and offers a local chat address for your own apps. It is for one user on one Mac and answers one request at a time. Fast mode on an M4 Max is the exception: there up to eight requests to Muse Glimmer or Qwen4 are answered at once.

[Install the beta](docs/BETA.md) · [What is new](docs/RELEASE_0.34.0b1.md) · [All options](docs/NATIVE_ENGINE.md)

| Mode | What you get | Use it for |
| --- | --- | --- |
| **Exact** (default) | Made to give the same scores as llama.cpp b13044 | Any supported model. Check yours with `--verify` |
| **Fast** (experimental) | Rounds numbers to save time, so answers can differ | Qwen4 on the M5 family and an M4 Max, Muse Glimmer on an M4 Max |

| Mac | Checked before the beta |
| --- | --- |
| M5, 10 GPU cores, 32 GB | Qwen3.5 9B: [same scores, tokens and text as llama.cpp](evidence/beta/README.md) |
| M2, 16 GB | Qwen3.5 0.8B and 9B: [same scores, tokens and text as llama.cpp](evidence/beta/README.md) |
| M4 Max, 32 GPU cores, 36 GB | Tested after the beta, in exact mode: Qwen3.5 0.8B and Muse Glimmer 30B [with the scores and tokens of llama.cpp](docs/INFERENCE_COMPARISONS.md#muse-glimmer-15-30b). Since 1 January 2027 fast mode takes [MetalPort's own engine](docs/NATIVE_ENGINE.md#metalports-own-engine) for Muse Glimmer and Qwen4 there, from macOS 26 on, once you have [built and added it](docs/BETA.md#our-own-engine-muse-glimmer-and-qwen4-on-an-m4-max) |
| M1, M3, other M4 | Not tested yet |

**How fast is it?** With our own engine, Muse Glimmer 30B wrote **90 to 91 tokens/s on an M4 Max, Splash 1.9.3 74**, and a whole answer of 256 tokens took 3.2 instead of 4.4 s (means of 12 questions in three rounds, one request at a time, an early build of 1 January 2027). **Qwen4 35B-A3B began its answer after 0.16 s** there for 190 tokens and after 2.0 s for 3,900, Splash after 0.18 and 2.3 s. Both wrote about equally fast, 175 and 172 tokens/s (medians and means of three rounds). [Speeds and known weak points](docs/NATIVE_ENGINE.md#metalports-own-engine). On the M5 with macOS 26, exact mode read a 2,048-token Muse Glimmer 30B prompt **53–57% faster** than llama.cpp in three rounds. On the M2 it is [about as fast as llama.cpp](docs/NATIVE_ENGINE.md#which-macs). Splash and uzu finished long Qwen4 requests sooner than MetalPort on an M5 Max. [See the comparison](docs/INFERENCE_COMPARISONS.md).

**Text that repeats.** On an M5, **repetitive copy requests took 14.7–40.9% less time** across SmolLM2, Qwen2.5 and Qwen3.5 with verified token lookup. We compared five pairs per model in an earlier build of the engine with fresh prompts and 64 output tokens. Ordinary prose results varied. [See the measurements and limits](docs/NATIVE_ENGINE.md#m5-results).

## What else we tested

| On the same M5 | What we measured |
| --- | --- |
| **25 of 25 scripts ran unchanged** | We tested [selected vision, language and speech scripts](GUIDE.md#where-it-works) with automatic CPU fallback disabled. |
| **96 of 96 generations matched** | [Flan-T5 and T5](benchmarks/field/CONTINUITY.md#installed-wheel) returned the same tokens as Transformers on translation, summarization and question answering through the end token or a 24-token limit. |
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

**Running Qwen3-VL-8B in FP16 or BF16?** Use PyTorch **2.11 or newer** for native MPS. On M4 Pro, 2.9.1 and 2.10.0 produced wrong tokens. [2.11.0 was the first tested build to pass both precisions](benchmarks/community/REPORTS.md#m4-pro-native-decode-by-pytorch-version). The install above is for image classification. [Check your Mac](benchmarks/community/REPORTS.md#local-reproduction-on-m5) before trusting BF16 timings.

## Which Macs can run MetalPort?

This section covers PyTorch projects. For GGUF models, see [the engine](#keep-a-local-model-ready).

On **M1 through M4**, MetalPort can now test compatible kernels on your Mac and pick a faster one when the results match. We have [compatibility tests on an M2](benchmarks/field/two_devices/M2.md), earlier community results on M4 Pro and full local validation on M5. We still need benchmark reports from M1, M2, M3 and base M4. [See the hardware matrix](benchmarks/community/HARDWARE.md).

## Benchmark your Mac

After [installing MetalPort](#get-started), run these commands from the repository root. The quick test needs no model downloads.

```sh
metalport benchmark --validate-hardware --output my-mac.json
python benchmarks/community/compare.py my-mac.json
```

The first command includes attention and device checks. Install the optional `.[mlx]` extra to include FastWan rotary. The second command shows your times next to the official results and reports how much more or less time your Mac took. **Lower is faster.** Small differences can vary between runs.

### Official Mac GPU results

We ran the current build on a **10-core M5 with 32 GB**. The first three times are medians of 21 warm FP32 calls through MetalPort. FastWan measures one complete 81-frame render at 480p.

| GPU | PyTorch | Vision | Feed-forward | Dense attention | FastWan total |
| --- | ---: | ---: | ---: | ---: | ---: |
| [M5](evidence/community/selection/m5.json) | 2.9.1 | 1.409 ms | 3.891 ms | 1.559 ms | 94.94 s |
| [M5](evidence/community/selection/m5-2.14.0.json) | 2.14.0 | 1.452 ms | 3.859 ms | 0.981 ms | Untested |
| [M5](evidence/community/selection/m5-2.15.0.json) | 2.15.0 | 1.463 ms | 3.866 ms | 0.979 ms | Untested |

**How fast is attention?** At 1,024 tokens, dense attention ran **1.76× faster** than native MPS on PyTorch 2.9.1. The two paths were within 3% on 2.14.0 and 2.15.0.

At 8,192 cached tokens, a single FP16 grouped attention call ran **15.16× faster** than native MPS on PyTorch 2.9.1, **1.88× faster** on 2.14.0 and **1.87× faster** on 2.15.0. Native MPS won both 4,096-token cases on the two newer builds. [See the paired measurements and rejected optimizations](PERFORMANCE.md#current-m5-benchmark).

Use `--decode` for a shorter test that includes [grouped attention](benchmarks/community/README.md#cached-attention-on-apple-silicon) without downloading a model.

For the optional video test, follow the [FastWan setup](RUNNERS.md#fastwan-video-generation) first.

```sh
python -m metalport benchmark --fastwan --output video.json
python benchmarks/community/compare.py video.json
```

**Have another Mac GPU?** Paste the generated `.md` summary into a [GitHub issue](https://github.com/Reasonic/MetalPort/issues/new) and attach the matching `.json` report. Nothing is uploaded automatically.

[PyTorch 2.9.1 results](evidence/community/selection/m5.md) · [PyTorch 2.14.0 results](evidence/community/selection/m5-2.14.0.md) · [PyTorch 2.15.0 results](evidence/community/selection/m5-2.15.0.md) · [Benchmark guide](benchmarks/community/README.md)

## Use your own model

In your project's Python environment, install MetalPort and your usual model dependencies. From the project root, replace the script and arguments below with yours.

```sh
python -m pip install 'git+https://github.com/Reasonic/MetalPort.git'
metalport prepare .
metalport run --root . scripts/infer.py --seed 108
```

`prepare` inspects the source without running it. Review any warnings before using `run`, which executes the project with your permissions. Only run code you trust. For notebooks and apps, see the [Python API example](GUIDE.md#use-metalport-from-python).

## What works

- **DeepSeek 671B on a 32 GB Mac** · [DeepSeek-V3](benchmarks/field/STREAMING.md) and [DeepSeek-R1](benchmarks/field/R1.md) each generated two tokens through all 61 layers. Each test used about 75 GB of weights on disk. Streaming makes this possible, but it’s too slow for interactive chat.
- **Ready for inference** · Common PyTorch CUDA device calls, checkpoint loading and selected FlashAttention, xFormers, Mamba and quantized model paths.
- **CUDA kernels** · On the same [200 new kernels from 16 projects](benchmarks/field/README.md), successful M5 builds rose from **177 to 200**. All 200 matched CPU references on the tested inputs through both MetalPort and its CuPy adapter. [Run the kernel test on your Mac](benchmarks/field/README.md#run-200-real-kernels-on-your-mac).
- **CuPy** · In the [original 200-kernel test](benchmarks/cupy/RESTORED.md), 199 build with caller inputs restored. One incomplete solver still needs edits. On a separate [PTX test](benchmarks/field/PTX.md), MetalPort ran all **400 NVIDIA-generated kernels** on the M5 using only their assembly files.
- **Experimental** · The [optional compiler](GUIDE.md#experimental-compiler) handles selected CUDA C++, PyTorch extensions, Triton and CuPy kernels. It ran [pretrained InternImage-T](validation/round138/README.md) on a photo and loaded [all 16 Pointcept operators](validation/round137/README.md#pointcept) without edits to the upstream sources. Some Triton projects need an external compiler worker. You can also [train a custom attention layer](GUIDE.md#train-a-custom-attention-layer) on MPS.
- **Graph replay** · With [automatic attention](benchmarks/field/CONTINUITY.md#cached-generation), 12 pretrained decoders matched eager cached PyTorch on **22,540 replays**, including logits and KV caches. Full fusion can change token choices.
- **Dynamic shapes** · [Ten pretrained models](benchmarks/field/DYNAMIC.md) handled changing input sizes without recapture. All **100 replays** matched native MPS exactly. The optional Metal attention compiler also passed all 100 comparisons within tolerance.
- **Attention** · [Eight more pretrained models](benchmarks/field/ORDERED.md#eight-new-checkpoints) passed output and gradient checks across text, vision and speech. Four used attention dropout during training. See the [first eight models](benchmarks/field/TRANSFER.md#attention) for earlier results.
- **CUDA binaries** · [All 400 test kernels](benchmarks/field/SM89_FINAL.md) ran on the M5 from NVIDIA SM89 machine code alone. The test covers individual kernels built with CUDA 12.6. Other GPU architectures and NVIDIA driver behavior remain unverified.
- **Still in progress** · Arbitrary custom kernels, general training and distributed inference. TensorRT engines and NCCL remain unsupported.

[What works and what’s in progress](CHECKLIST.md#partial-items) · [Extended compatibility tests](benchmarks/frontier/NEXT.md) · [Tested models and kernels](validation/round134/README.md) · [Feature matrix](GUIDE.md#feature-support) · [Open work](CHECKLIST.md) · [API coverage](COMPATIBILITY.md) · [400 compiler checks](benchmarks/compatibility/README.md)

## Explore the results

- [Upscale video](RUNNERS.md) with BasicVSR++ at **10.29 frames/s** for 4× upscaling to 720p.
- [Generate video](RUNNERS.md) with FastWan. A **10-second clip at 720p** took **19 min 11 s**.

The video examples use dedicated runners. See [what it took to run five new projects](benchmarks/transfer/README.md) without editing their source.

[Same-Mac tests with native PyTorch, mpsify and TorchDevice](benchmarks/comparison/README.md) · [Full measurements](PERFORMANCE.md)

## Contribute

Found a script that still needs CUDA? [Open an issue](https://github.com/Reasonic/MetalPort/issues) with the upstream revision, your Mac and PyTorch versions, and the smallest example that reproduces the failure. Remove private paths and credentials first. See the [contributing guide](CONTRIBUTING.md) for tests and adapter guidelines.

MetalPort's original code is [MIT licensed](LICENSE). [Third-party notices](THIRD_PARTY.md) cover individual model implementations. Weights, datasets and generated media are excluded from the repository.
