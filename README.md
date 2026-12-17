# ![MetalPort — Same script. Mac GPU.](docs/assets/metalport.svg)

**Run CUDA-dependent PyTorch models on your Mac.** Keep your inference script, including calls like `.cuda()`. MetalPort routes supported operations to your Apple silicon GPU. Everything runs locally.

```sh
metalport run inference.py
```

[Get Started](#get-started) · [Use your own model](#use-your-own-model) · [What works](#what-works) · [Developer guide](GUIDE.md)

| On a MacBook with an M5 and 32 GB | What we measured |
| --- | --- |
| **25 of 25 scripts ran unchanged** | [Vision, language and speech examples](GUIDE.md#where-it-works). On the same selection, mpsify ran 4 and TorchDevice ran 0. |
| **190 of 190 token choices matched** | [Pythia and SmolLM](benchmarks/transfer/README.md) picked the same top token as the CPU at every tested position with full precision enabled. |
| **1.05 seconds per image** | [SDXL Turbo](PERFORMANCE.md#sdxl-turbo) generated a 512 × 512 image in one step, matching native PyTorch on the Mac. |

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
- **Experimental** · The [optional compiler](GUIDE.md#experimental-compiler) handles selected CUDA C++, PyTorch extensions, Triton and CuPy kernels. Some Triton projects need an external compiler worker.
- **Still in progress** · Arbitrary custom kernels, general training and distributed inference. NVIDIA binaries, TensorRT engines and NCCL require capabilities MetalPort does not provide.

[Feature matrix](GUIDE.md#feature-support) · [Open work](CHECKLIST.md) · [API coverage](COMPATIBILITY.md) · [400 compiler checks](benchmarks/compatibility/README.md)

## Explore the results

- [Upscale video](RUNNERS.md) with BasicVSR++ at **10.29 frames/s** for 4× upscaling to 720p.
- [Generate video](RUNNERS.md) with FastWan. A **10-second clip at 720p** took **19 min 11 s**.
- [Compare energy use](GUIDE.md#how-much-work-per-watt-hour). Metal tuning produced **27% more frames per watt-hour** on one frame interpolation workload.

The video examples use dedicated runners. See [what it took to run five new projects](benchmarks/transfer/README.md) without editing their source.

[M5 vs NVIDIA, mpsify and TorchDevice](benchmarks/comparison/README.md) · [Full measurements](PERFORMANCE.md)

## Contribute

Found a script that still needs CUDA? [Open an issue](https://github.com/Reasonic/MetalPort/issues) with the upstream revision, your Mac and PyTorch versions, and the smallest example that reproduces the failure. Remove private paths and credentials first. See the [contributing guide](CONTRIBUTING.md) for tests and adapter guidelines.

MetalPort's original code is [MIT licensed](LICENSE). [Third-party notices](THIRD_PARTY.md) cover individual model implementations. Weights, datasets and generated media are excluded from the repository.
