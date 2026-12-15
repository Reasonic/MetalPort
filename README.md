# MetalPort

Run supported CUDA-dependent PyTorch inference scripts on Apple silicon without editing their source. MetalPort redirects common device requests to MPS and replaces selected CUDA operations with PyTorch or Metal implementations. The compatibility layer runs locally and requires no AI service.

[Getting started](COMPATIBILITY.md) · [Model results](REAL_MODELS.md) · [Specialized runners](RUNNERS.md) · [Contributing](CONTRIBUTING.md)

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

## Evidence

MetalPort 0.12 ran [six unmodified pretrained demos](REAL_MODELS.md) on CPU. Four previously stopped at a missing CuPy import. The suite checks output quality and source integrity. These six demos still need a full MPS validation pass. The specialized Mac runners have separate tests and measurements.

## License

MetalPort's original code is available under the [MIT License](LICENSE). See [third-party notices](THIRD_PARTY.md) for individual model implementations. Model weights, datasets and generated media are excluded from this repository.
