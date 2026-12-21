# Community results and follow-ups

The external reports below describe specific machines and releases. Use the [comparison tool](README.md) for measurements from the same runtime and PyTorch version. None of these community submissions replaces a bundled M5 reference.

## M5 Ultra and FastWan rotary validation

The [M5 Ultra submission from iMoD](https://github.com/Reasonic/MetalPort/issues/1) covers an 80-core Mac Studio with 256 GB, macOS 27.0, PyTorch 2.9.1 and MetalPort 0.23.0. We read the final ten FP32 JSON reports, checked matching settings and recalculated each median from 21 calls. Medians across those ten runs, in milliseconds, are below. The last digit can differ from the issue's rounded values.

| Workload | Native MPS | MetalPort | Runs where MetalPort was faster |
| --- | ---: | ---: | ---: |
| Vision | 0.6182 | 0.5036 | 8/10 |
| Feed-forward | 0.8255 | 0.7605 | 9/10 |
| Dense attention, 1,024 tokens | 0.4750 | 0.5084 | 0/10 |

The ten video reports agree on settings and output hash. Median total time was 13.14 s, with 10.37 s spent denoising. All used unfused rotary. There is no evidence from these runs for a fusion speedup on Ultra.

[Issue #3](https://github.com/Reasonic/MetalPort/issues/3) reports two reference/fused pairs on each of two other chips, with order reversed for the second pair. Each render used 832 × 480, 81 frames, seed 108, three dense steps and the tiny decoder. The reporter matched all three latents, all 81 RGB frames and encoded bytes **within each Mac**. Hashes differed across Macs.

| GPU | macOS | Reference → fused total, seconds | Current policy with MLX 0.32.5 |
| --- | --- | --- | --- |
| M4 Pro, 20 cores | 27.3 | 155.22 → 150.39 and 166.68 → 152.65 | Explicit trial |
| M5 Max, 40 cores | 27.3 | 30.33 → 22.08 and 24.26 → 25.73 | Explicit trial |
| M5 Ultra, 80 cores | 27.0 | No paired run | Explicit trial |
| M5, 10 cores | 26.6.2 | [Local validation](../../RUNNERS.md#fastwan-video-generation) | Automatic for the verified layout |

The trial uses the chip name and exact software versions. Core count and RAM describe the reports. They are not additional controls. The option keeps unrelated MLX kernels on their existing policies. The new probe compares FP16 bits at 1, 144, 8,184 and 8,192 rows. A failed probe prevents explicit activation.

For another submission, follow the [runner setup](../../RUNNERS.md#fastwan-video-generation). Use new output names, alternate order in fresh processes and keep the same prompt, decoder and seed. Share the verifier's paired results, software versions and chip details. A consistent gain in both total and denoising time plus identical outputs across several prompts and the larger layout would support widening automatic selection.

```sh
python fastwan_long.py --tiny --width 832 --height 480 --frames 81 --fps 16 --seed 108 --name ref480 --no-fused-rotary
python fastwan_long.py --tiny --width 832 --height 480 --frames 81 --fps 16 --seed 108 --name trial480 --fused-rotary
python verify_fastwan_fusion.py ref480 trial480
```

## M5 Max causal prefill

The [issue #2 reporter](https://github.com/Reasonic/MetalPort/issues/2) verified the fix on an M5 Max with PyTorch 2.9.1. The implicit low-precision preflight failed as expected. Explicit prefill restored all eight reference IDs and the comparator kept the results local. This confirmation predates the separate decode audit. A triangular prompt mask alone cannot validate later single-query calls.

## M4 Pro timings and BF16 decode

[Issue #6 from Mega Wiz](https://github.com/Reasonic/MetalPort/issues/6) used a 16-core M4 Pro with 64 GB, macOS 26.5.2 and MetalPort 0.28.0. Each entry is the reported median time in ms across five runs, native MPS followed by MetalPort. The native attention implementation changed considerably across PyTorch builds.

| Workload | 2.9.1 native / MetalPort | 2.15.0 native / MetalPort |
| --- | ---: | ---: |
| Vision | 1.435 / 1.110 | 1.244 / 1.171 |
| Feed-forward | 2.702 / 2.699 | 2.729 / 2.747 |
| Dense attention, 1,024 tokens | 1.967 / 1.296 | 0.696 / 1.216 |
| GQA, 1 × 4,096 | 1.649 / 0.299 | 0.202 / 0.284 |
| GQA, 4 × 4,096 | 1.744 / 0.453 | 0.329 / 0.436 |
| GQA, 1 × 8,192 | 7.220 / 0.629 | 0.687 / 0.687 |

These timings are FP32 and FP16. The separate **BF16** model fault affected 49 of 540 native single-query calls on the reporter's 2.9.1 installation and zero on 2.15.0. Synthetic inputs passed.

### Local reproduction on M5

The [recorded checks](../../evidence/community/issues/qwen3-vl-8b.json) used Qwen3-VL-8B-Instruct in text-only mode, Transformers 4.57.3, the first 6,000 characters of its model card, 1,601 prompt tokens, and 16 greedy output tokens. All twelve prefill cases passed in every run. The 15 decode steps each performed 36 attention calls. For each call we independently calculated grouped attention in FP64 on CPU using the actual inputs. Nonfinite outputs or relative L2 error above 5% fail the check. Each column below is a fresh process. The audits include CPU copies and are unsuitable for timing.

| Implementation | Failures, run 1 | Failures, run 2 |
| --- | ---: | ---: |
| Native PyTorch 2.9.1 | 540/540 | 540/540 |
| MetalPort on PyTorch 2.9.1 | 0/540 | 0/540 |
| Native PyTorch 2.15.0 | 0/540 | 0/540 |

Both MetalPort runs used the dense Metal GQA kernel on every decode call. Their 16 IDs matched the recorded native 2.15.0 sequence exactly. Native 2.9.1 repeated punctuation. The maximum relative error was 0.189% for MetalPort and 0.258% for native 2.15.0. This establishes an affected build and a working build on this input. The first fixed release and the upstream cause remain unknown.

The test requires about 17.6 GB of model files. Our 32 GB M5 used MPS high and low watermark ratios of 1.0 and 0.82. The reporter used 0.5 and 0.4 on a 64 GB Mac. Use a fresh environment per PyTorch build with the matching torchvision if installed. Run each command independently. The native command exits nonzero on a bad result. Only the explicit download command accesses the model host.

```sh
python -m pip install 'transformers==4.57.3' 'accelerate==1.11.0' .
hf download Qwen/Qwen3-VL-8B-Instruct --revision 0c351dd01ed87e9c1b53cbc748cba10e6187ff3b --local-dir .cache/qwen-vl
export PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1 PYTHONPATH=.
python benchmarks/community/causal_check.py --model .cache/qwen-vl
python benchmarks/community/causal_check.py --model .cache/qwen-vl --metalport
```

The standalone probe patches SDPA only during generation in its own process. It records shapes, errors, generated token IDs and dispatch counts. The prompt is public. No activations or weights are saved.
