# MetalPort 0.15 · Automatic PyTorch inference on Apple silicon

MetalPort redirects common single-GPU CUDA device requests and selected imports in trusted Python inference scripts. It uses local rules and PyTorch. Execution requires no LLM, API key, conversion service or Internet connection once the needed packages and weights are present.

Read the [six-model validation report](REAL_MODELS.md) for tested versions and limitations.

## New in v0.15

The [CUDA and Triton adapters](PERFORMANCE.md#custom-cuda-and-triton-kernels) add inference support for three operator families. The [replay guide](experiments/next/round18/README.md) shows how to set the project root and run the original scripts. Keep model sources beneath the root. Installed packages outside it remain outside the transformation scope.

| Upstream contract | Local implementation and limits |
| --- | --- |
| Compiled filtered Snake activation | A reviewed build recipe and matching CUDA, C++ and header digests select a Metal shader. FP32 batch × channels × time, 2× sampling, replication padding, 12-tap filters and per-channel log parameters only |
| Gated selective scan and Triton state update | Metal recurrence with FP32 accumulation, FP16 or FP32 inputs, up to 32 state elements, shared input-dependent B/C, softplus, bias, skip and gate. The single-step route updates the caller's state in place |
| Triton residual RMSNorm and LayerNorm | PyTorch operations on the selected device with FP32 normalization and optional residual output. Inference only |

For the reviewed graph-enabled decoder, MetalPort selects upstream eager decoding and reports `cuda_graph/eager`. The adapter rejects CUDA event timing. Unknown graph dispatchers and arbitrary CUDA or Triton source still need review. A simple if/else that only selects a Torch device, optionally seeding CUDA, now follows the requested accelerator. Standalone capability checks keep their native behavior.

MetalPort supports legacy `tensor.type(name)` calls with common CUDA tensor type strings and the corresponding strings returned by MPS tensors. This lets code construct a grid on CPU and convert it with `grid.type(features.type())` on MPS. Explicit unsupported types still use PyTorch's error handling.

For projects that pass NumPy float64 arrays directly to `torch.as_tensor` or `torch.tensor` with an MPS or redirected CUDA device, the runner offers `--exact-fp32-inputs` before the script path. The Python equivalent is `exact_fp32_inputs=True`. The option permits FP32 only when the dtype is inferred and every value is finite and survives the FP32 round trip. Explicit dtypes and CPU inputs keep their usual behavior. The check protects the input values. Later calculations can still differ in FP32, so compare outputs with a reference. This option is off by default and was tested on [SAM point prompts](PERFORMANCE.md#three-more-vision-projects).

See [placement and Metal tuning](SPEED.md) for the optional lower-overhead source mode and per-shape kernel trials. Both are opt-in.

## Try the included example

Use Python 3.11 or newer and an arm64 PyTorch build with MPS support on the Mac. From the extracted source directory, install the local package in a virtual environment. The core dependency is PyTorch 2.9 or newer. The tested version is 2.9.1.

```sh
python -m pip install .
metalport prepare examples/compat --strict
metalport run --device cpu examples/compat/inference.py --tokens 19
metalport run --report routes.json examples/compat/inference.py --tokens 19
```

The example starts with a CUDA-oriented module and an import from FlashAttention. It checks the result against an explicit CPU attention calculation. The final command targets MPS. Use a fresh report path for each invocation. The report records relative source paths, applicable rules and observed call counts. A source rule can occur in an unexecuted branch. Counts for adapters record completed calls.

## Run a model

Install the model's ordinary dependencies and obtain its weights according to its instructions. In the model repository, start with the inspection commands.

```sh
metalport audit .
metalport prepare . --json
metalport run --root . --report inference-routes.json scripts/infer.py --seed 108
```

- **audit** and **diff** remain source inspection tools. The proposed MPS edits from diff are independent of the automatic runner.
- **prepare** compiles a plan in memory without importing Torch or running the target. It examines Python files, native CUDA files, requirements text files and pyproject.toml. It checks for missing top-level packages, including potentially optional imports. It does not install dependencies. With `--strict`, review items or an empty scan produce a nonzero exit status. A clean plan cannot establish runtime compatibility.
- **run** executes trusted code with the caller's permissions, just like Python. It builds routes on demand and requires no saved plan. Put runner options before the script. Arguments after it belong to the target. The root defaults to the script directory. Set `--root .` for sibling packages. The runner leaves source and bytecode for transformed files unchanged. The script can still read, write, download and execute code. Review unfamiliar projects first.
- The default target is MPS. If MPS is unavailable the session fails. Explicit `--device cpu` is useful for compatibility checks. MetalPort rejects `PYTORCH_ENABLE_MPS_FALLBACK=1` on MPS. Application code can still choose CPU operations. Use `model.eval()` in your inference code.

## Python API

```python
import torch
import metalport

with metalport.enable() as run:
    model = torch.nn.Linear(4, 2).eval().cuda()
    x = torch.ones(1, 4, device="cuda")
    print(model(x), run.counts)
```

For a longer scope, call `metalport.enable()` followed by `metalport.disable()` in a finally block. Activation takes effect immediately. Prefer the context manager to restore the previous inference and device modes on errors. The placement mode uses PyTorch's TorchFunctionMode. It leaves Torch's global CUDA functions and capability probes intact.

To route dependency imports and recognized runtime calls in local source modules, pass `root="."` and import your model **inside** the context. The directory must already be on the Python import path. The root hook applies to newly imported Python source under that directory. It cannot rewrite an already compiled caller, installed libraries outside the project, or previously imported modules. Imported modules remain in Python's module cache. Use a fresh CLI process for independent projects. Use one scope per thread and avoid concurrent module imports, nested scopes or multiprocessing.

## Supported boundary

| Request | Behavior |
|---|---|
| Tensor or module `.cuda()`, `.to("cuda:0")`, common Torch factories with `device=`, `torch.device("cuda")` | Redirect device zero. Reject other CUDA indices. Leave explicit CPU, other devices and dtype-only casts alone. |
| Literal `"cuda" if torch.cuda.is_available() else "cpu"` | Select the target inside transformed source. Standalone CUDA capability checks keep their native behavior. |
| Direct Torch checkpoint loads in transformed source | Map CUDA and CUDA device zero tags to the selected device by default. Preserve CPU tags, custom map functions and PyTorch's weights-only policy. |
| Direct `torch.cuda.synchronize()` and `empty_cache()` | Call MPS equivalents or finish immediately on CPU. |
| Torch Hub URL loaders and model zoo aliases | Apply the same checkpoint mapping while preserving loader options. |
| CUDA seeds and autocast contexts | Seed the selected device and route FP16 or BF16 autocast scopes. Availability probes retain PyTorch behavior. |
| Local `torch.nn.functional.grid_sample` calls | For 2D bilinear border sampling with `align_corners=True`, clamp normalized coordinates to the outer pixel centers on MPS. Other modes use PyTorch directly. |
| Recognized local CuPy modules | Replace four reviewed extensions with correlation and adaptive separable convolution in FP32. See the [registry](metalport/extensions.py). |
| FlashAttention function and packed QKV imports | Dense BTHD inference through PyTorch SDPA. Restrictions include equal heads, no local windows, no dropout and no ragged sequences. |
| Single-device DataParallel | Keep the wrapped module and checkpoint key prefixes on one device. Multiple GPUs and interprocess CUDA memory sharing remain unsupported. |
| Mamba selective scan imports | Grouped FP32 scan and the gated FP16/FP32 inference subset described above. |
| MMCV modulated deformable convolution imports | Supported FP32 subset. Install compatible torchvision, for example via `python -m pip install '.[vision]'`. Other MMCV imports may still require MMCV. |

Source rules support explicit imports of known symbols. The authoritative list is in [audit.py](metalport/audit.py). Alias handling is heuristic. Dynamic imports, arbitrary CUDA extensions, custom Triton programs, streams, CUDA graphs, fused quantization formats, distributed execution and training may require new adapters. Other precision policies, generators and compiled graphs need individual review. The package provides no binary emulation. Choose representative inputs and compare model outputs with a known reference before relying on a new port.

## Local checks

```sh
python -m unittest discover -s tests -p 'test_compat.py'
python -m unittest discover -s tests -p 'test_framework.py'
python -m unittest discover -s tests -p 'test_motion.py'
python -m unittest discover -s tests -p 'test_speed.py'
```

The [example report](evidence/compat-smoke.json) shows an unchanged two-file script using SDPA. The [nGPT check](evidence/compat-ngpt.json) uses the unedited NVIDIA model definition with a small random configuration, FP32 outer layers and BF16 attention inputs. The final logits had 0.0172% relative L2 error versus an explicit CPU attention reference and the same top token. This checks wiring and one numerical example. The [six pretrained projects](REAL_MODELS.md) also passed on MPS with dynamic placement and with tuned source placement.

To repeat that optional check, place the [pinned nGPT model file](https://github.com/NVIDIA/ngpt/blob/ed19eb232380d41a9d71024b58d2403937d8f2c9/model.py) at `.cache/sources/ngpt.py`, install NumPy, then run `python validate_compat.py`. The check verifies its SHA-256 before import. The source bundle omits third-party models, weights, caches and generated media.
