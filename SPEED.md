# MetalPort 0.15 · Placement overhead and Metal kernel selection

## Choosing a placement mode

Use the default dynamic mode with unfamiliar code. It intercepts PyTorch operations throughout the inference scope, including those inside installed dependencies. For projects whose CUDA requests appear directly in local Python files, test source mode.

```sh
metalport run --device cpu --placement source --report fast.json examples/compat/inference.py --tokens 19
metalport run --placement source --root . --report routes.json scripts/infer.py
```

Source mode activates placement only around direct calls to `.cuda()`, `.to()`, recognized `torch.device` constructors and calls carrying a CUDA device keyword. It checks unpacked keyword arguments before activating the mode. The ordinary tensor operations in a model forward pass bypass Python interception. Script files stay unchanged. Runtime routing for recognized operator imports, checkpoint loading, autocast and synchronization remains active.

Source mode cannot intercept arbitrary dynamically constructed functions, stored method aliases, or device requests hidden in other packages. Use dynamic mode if a model uses those patterns. In Python, use `with metalport.enable(root=".", placement="source") as run:` and import the local module inside the scope. The calling file has already been compiled. Calls outside transformed code keep their original behavior. Always compare outputs on representative inputs before switching modes.

## Local experiment with temporary tensors

Version 0.15 adds an optional Python helper for deterministic inference with resident MPS inputs. A temporary mask or grid constructed without a device normally starts on CPU. Moving the factory to MPS can avoid a transfer. Scoping this behavior to a single forward keeps checkpoint loading and CPU preprocessing unchanged.

```python
import torch
from metalport.factories import tune_factories

# model is already in eval mode on MPS. Both examples are MPS tensors.
with torch.inference_mode():
    predict, report = tune_factories(model, [(example_a,), (example_b,)])
    prediction = predict(next_input)
```

Use a pure callable with positional tensor inputs and one floating tensor output. Calibration executes it repeatedly. Avoid random sampling, stateful decoders, in-place input updates, CPU-only operations and data-dependent device choices. The helper checks the sample outputs for finite values, matching layouts and identical bytes. It requires a median speedup of at least 1.03× and a majority of paired wins on **each** example. The scoped path uses PyTorch's MPS device context only during the forward. Unseen shapes, strides, offsets, dtypes and devices use the original callable, as do keyword calls and changes to inference or autocast settings.

The choice lives in the returned callable. Recalibrate after changing the model, weights, runtime or precision policy. The checks cover only the supplied examples. Validate held-out inputs before relying on a choice. The [M5 comparison](PERFORMANCE.md#unimatch-and-swin2sr) reports calibration separately from resident latency. The CLI defaults are unchanged.

## CPU results

Pretrained nanoGPT forward passes on the M5 CPU. Batch 1, one thread, FP32, PyTorch 2.9.1. All outputs matched native PyTorch exactly. Another workload was active. Small differences around zero are within the observed timing variation.

| Tokens | Native | 0.12 dynamic | 0.13 dynamic | 0.13 source |
|---:|---:|---:|---:|---:|
| 1 | 0.808 ms | 0.958 ms | 0.927 ms | 0.804 ms |
| 128 | 8.473 ms | 8.728 ms | 8.742 ms | 8.401 ms |
| 256 | 15.857 ms | 16.356 ms | 16.489 ms | 15.994 ms |

Using per-round paired ratios, one-token overhead relative to native was 18.5% for the old mode, 15.8% for the updated dynamic mode and 0.2% for source mode. At 128 and 256 tokens the source-mode differences were +0.4% and −1.0%. Longer sequences showed no consistent benefit from changing the dynamic path.

These are pooled latency medians from 96 timed groups per cell, with rotating order, reversed every four rounds. The paired percentages use the median of individual within-round ratios, so they can differ from ratios of the table medians. Each group averaged eight, two or one forward passes respectively. Module loading, model setup, entering the outer inference context and output comparisons are outside the timer. There is no KV cache. A one-token forward is not a sustained tokens-per-second test.

[Run 1](evidence/placement/run-1.json) · [Run 2](evidence/placement/run-2.json) · [Run 3](evidence/placement/run-3.json)

[benchmark_placement.py](benchmark_placement.py) checks the original 0.12 wheel hash before loading the previous placement implementation alongside the current runtime. It requires that wheel in `dist/` and the pinned nanoGPT files from [the six-model validation](REAL_MODELS.md) in `.cache/compat-real/`. With both present, run `python benchmark_placement.py --out new-run.json`. Use a fresh filename per process. The same weights are shared by native and transformed model definitions.

## Experimental Metal candidates

```sh
metalport run --placement source --tune-metal --report kernels.json inference.py
```

Opt in for repeated MPS workloads with stable shapes. In Python, pass `tune_metal=True` to `metalport.enable` and inspect `run.choices.reports`. Ordinary runs keep the existing reference implementations. The candidates are scoped to the automatic adapters. Specialized MLX runners such as FastWan are unaffected.

| Adapter | Candidate | Reference |
|---|---|---|
| FP32 optical flow correlation | One Metal dispatch over batch, displacement and position | Shifted PyTorch products |
| FP32 adaptive separable convolution | Fused local reductions without broadcast window products | Tiled PyTorch implementation |
| Equal-length FP16 FlashAttention with default scale | Optional [flash-attn-mps](https://github.com/SuperMarioYL/flash-attn-mps) on PyTorch 2.14+ | PyTorch SDPA |

The two motion kernels are bundled. The attention provider requires a separate compatible environment. It is never downloaded automatically. The development environment uses PyTorch 2.9.1, so this provider is unavailable there.

For each distinct operation, device, dtype, shape, stride, storage-offset category and scalar settings, the selector checks one observed input, warms both implementations and measures six synchronized trials per eligible implementation, alternating the order. It requires a speed ratio of at least 1.05×, the original output contract and finite outputs. FP32 limits are 0.00002 maximum absolute error and 0.00001 relative L2 error. The FP16 limits are 0.002 and 0.001. Missing providers, rejected trials and timings appear in the report. The first 32 decisions are cached within a single scope. Other shapes use the reference. Inputs and outputs are never cached by the selector.

Calibration adds startup work and can increase total latency for one-off requests. A numerical check on one input cannot guarantee agreement on future data. Compare full model outputs separately. Avoid enabling selection in production until validating it on the target Mac.

### M5 GPU checks

Both shaders compiled on the M5. [Seven direct comparisons](evidence/kernel-checks.json) against independent CPU arithmetic passed with maximum absolute error of 2.39 × 10⁻⁷ or less. The selector chose Metal on all five correlation shapes and on the 51×51 separable kernel. For the small 3×5 filter, 0.482 vs 0.492 ms fell short of the 5% gate, so the tiled reference stayed active. FP16 causal attention used SDPA with maximum absolute error of 0.00125 vs FP32 CPU.

The first routed call after the direct shader test took 36–180 ms per synthetic signature including calibration and one result. The median cached call took 0.25–3.82 ms depending on shape. These synthetic inputs differ from the real video frames. The [full model checks](REAL_MODELS.md) exercised the selected shaders on real activations, including [SepConv](evidence/tuned-mps/sepconv.json) and [PWC-Net](evidence/tuned-mps/pwc.json).

On an idle Apple GPU, run the following from the source tree. Choose fresh report paths when checked-in evidence exists.

```sh
python validate_metal_candidates.py --out replay-kernels.json
python validate_real.py --device mps --placement source --tune-metal --wheel dist/metalport-0.13.0-py3-none-any.whl --out replay-tuned
```

The first command directly executes the kernels against independent CPU references so a fallback cannot hide a failing implementation. The second exercises the selection policy in the original projects.
