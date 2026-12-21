# Community results and follow-ups

The external reports below describe specific machines and releases. Use the [comparison tool](README.md) for measurements from the same runtime and PyTorch version. None of these community submissions replaces a bundled M5 reference.

## M5 Ultra and FastWan rotary validation

The [M5 Ultra submission from iMoD](https://github.com/Reasonic/MetalPort/issues/1) covers an 80-core Mac Studio with 256 GB, macOS 27.0, PyTorch 2.9.1 and MetalPort 0.23.0. We read the ten FP32 JSON reports from the 0.23.0 submission, checked matching settings and recalculated each median from 21 calls. Medians across those ten runs, in milliseconds, are below. The last digit can differ from the issue's rounded values.

| Workload | Native MPS | MetalPort | Runs where MetalPort was faster |
| --- | ---: | ---: | ---: |
| Vision | 0.6182 | 0.5036 | 8/10 |
| Feed-forward | 0.8255 | 0.7605 | 9/10 |
| Dense attention, 1,024 tokens | 0.4750 | 0.5084 | 0/10 |

The ten original videos used unfused rotary and had the same output hash. Median total time was 13.14 s, including 10.37 s of denoising.

### M5 Ultra follow-up on 0.33.0

[iMoD repeated the benchmark](https://github.com/Reasonic/MetalPort/issues/1#issuecomment-7909894802) on the same Mac Studio at [2d1681e](https://github.com/Reasonic/MetalPort/commit/2d1681efdf6bb2523934d7a6c54ada75a9fcf66d) with PyTorch 2.9.1 and MLX 0.32.5. These are the reported medians of ten run medians. MetalPort was faster in all ten runs for each workload.

| FP32 workload | Native MPS | MetalPort | Speedup |
| --- | ---: | ---: | ---: |
| Vision | 0.9007 ms | 0.5060 ms | 1.78× |
| Feed-forward | 1.4002 ms | 0.7981 ms | 1.75× |
| Dense attention, 1,024 tokens | 0.4856 ms | 0.3920 ms | 1.24× |

Compare the two paths within this submission. The machine was under some load and native vision and feed-forward times increased substantially since the first submission. MetalPort dense attention improved from 0.5084 to 0.3920 ms across submissions.

The reporter also ran **ten FastWan pairs** in separate processes, alternating order, at 832 × 480 with 81 frames, seed 108 and the tiny decoder. All three latent tensors, all 81 RGB frames and the MP4 bytes matched within every pair. Each fused step made 240 calls. Reported median total time fell from **13.73 to 13.47 s** (about 1.9%), and denoising from **10.82 to 10.63 s**. Denoising improved in all ten pairs and total time in nine. The first reference included a cold start. In pair five, fusion took 0.06 s longer overall and the verifier exited with status 1 despite exact output.

### FastWan comparison across Macs

[Issue #3](https://github.com/Reasonic/MetalPort/issues/3) reports two reference/fused pairs on each of two other chips, with order reversed for the second pair. Each render used 832 × 480, 81 frames, seed 108, three dense steps and the tiny decoder. The reporter matched all three latents, all 81 RGB frames and encoded bytes **within each Mac**. Hashes differed across Macs.

| GPU | macOS | Reference → fused total, seconds | Previous policy with MLX 0.32.5 |
| --- | --- | --- | --- |
| M4 Pro, 20 cores | 27.3 | 155.22 → 150.39 and 166.68 → 152.65 | Explicit trial |
| M5 Max, 40 cores | 27.3 | 30.33 → 22.08 and 24.26 → 25.73 | Explicit trial |
| M5 Ultra, 80 cores | 27.0 | 13.73 → 13.47 (reported medians, ten pairs) | Explicit trial |
| M5, 10 cores | 26.6.2 | [Local validation](../../RUNNERS.md#fastwan-video-generation) | Automatic for the verified layout |

The [current selector](HARDWARE.md#automatic-selection) checks the GPU directly and times the full chunk after four exact FP16 probes. An explicit trial still requires those probes. These earlier submissions document hardware coverage for the reported versions.

For another submission, follow the [runner setup](../../RUNNERS.md#fastwan-video-generation). Use new output names, alternate order in fresh processes and keep the same prompt, decoder and seed. Share the verifier's paired results, software versions and chip details. Compare denoising and total times across several prompts and the larger layout to check whether faster rotary operations improve whole-video performance. Verify the outputs within each pair.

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

These timings cover FP32 and FP16. The following BF16 test checks numerical correctness separately.

### M4 Pro BF16 correction and verification

[Mega Wiz corrected its original count](https://github.com/Reasonic/MetalPort/issues/6#issuecomment-7914127116) after rerunning Qwen3-VL-8B-Instruct on the same 16-core M4 Pro at [2d1681e](https://github.com/Reasonic/MetalPort/commit/2d1681efdf6bb2523934d7a6c54ada75a9fcf66d). The original script missed nonfinite outputs because `NaN > 0.05` is false. When nonfinite outputs count as failures, **all 540 native decode calls failed in each PyTorch 2.9.1 run**. All 12 synthetic prefill checks passed in every run.

| PyTorch 2.9.1 route | Failed calls, run 1 | Failed calls, run 2 | Maximum finite relative L2 error, runs 1 and 2 |
| --- | ---: | ---: | ---: |
| Native MPS | 540/540 | 540/540 | 341% and 227% |
| MetalPort | 0/540 | 0/540 | 0.192% and 0.192% |

Both MetalPort runs used dense Metal GQA for all 540 calls and matched all 16 token IDs in the [M5 reference](../../evidence/community/issues/qwen3-vl-8b.json). The reporter used fresh processes, disabled MPS fallback, Transformers 4.57.3 and Accelerate 1.16.0.

### M4 Pro native decode by PyTorch version

**For Qwen3-VL-8B-Instruct on native MPS, start with PyTorch 2.11 or newer and check your own build.** In the [reporter's follow-up](https://github.com/Reasonic/MetalPort/issues/6#issuecomment-7916568204), 2.11.0 was the earliest tested build to pass both FP16 and BF16. This applies to a text-only prompt of 1,601 tokens with 16 greedy output tokens. The upstream code change is unknown.

| Native PyTorch | BF16 failed calls | BF16 max finite relative L2 | FP16 failed calls | All 16 IDs matched in tested precisions |
| --- | ---: | ---: | ---: | --- |
| 2.9.1 | 540/540 twice | 341%, 227% | 540/540 | No |
| 2.10.0 | 540/540 | 184% | 540/540 | No |
| 2.11.0 | 0/540 | 0.247% | 0/540 | Yes |
| 2.12.0 | 0/540 | 0.247% | 0/540 | Yes |
| 2.13.0 | 0/540 | 0.259% | Unmeasured | Yes, BF16 only |
| 2.14.1 | 0/540 | 0.249% | Unmeasured | Yes, BF16 only |
| 2.15.0 | 0/540 | 0.262% | Unmeasured | Yes, BF16 only |

The reporter ran the repository's BF16 audit once per version except for two runs on 2.9.1. All 12 prefill checks passed on every build. BF16 diverged at the third generated token on both affected builds. The FP16 tests used the reporter's own script once per version. The last three FP16 attempts ran out of memory during loading.

On a BF16 recount on 2.9.1, **49 failed calls received finite inputs**. The other **491** already had nonfinite inputs. These counts include propagation of earlier errors. The reporter also counted 49 failures with finite inputs on each affected FP16 build.

### M4 Pro performance follow-up

The same reporter interleaved five runs per revision on the same day. Each cell gives the median of five native MPS time / MetalPort time ratios. Above 1× favors MetalPort. The two runtime hashes match [v0.28](https://github.com/Reasonic/MetalPort/tree/v0.28) (`1dd99b1c`) and [2d1681e](https://github.com/Reasonic/MetalPort/commit/2d1681efdf6bb2523934d7a6c54ada75a9fcf66d) (`2e0f1a6b`). The older benchmark used installed metadata and labeled both as 0.28.0. The [full ranges](https://github.com/Reasonic/MetalPort/issues/6#issuecomment-7916568204) show how much the runs varied.

| Workload | 2.9.1 · 0.28 | 2.9.1 · 0.33 | 2.15.0 · 0.28 | 2.15.0 · 0.33 |
| --- | ---: | ---: | ---: | ---: |
| Vision | 0.98× | 0.99× | 0.98× | 1.02× |
| Feed-forward | 1.00× | 1.00× | 1.00× | 1.00× |
| Dense attention, 1,024 tokens | 1.61× | 1.61× | 0.64× | 0.97× |
| GQA, 1 × 4,096 | 4.62× | 4.75× | 0.71× | 0.70× |
| GQA, 4 × 4,096 | 3.85× | 3.75× | 0.80× | 0.79× |
| GQA, 1 × 8,192 | 11.48× | 11.55× | 1.30× | 1.06× |

On 2.15.0 the newer build approached parity for dense attention. Native MPS remained faster at 4,096 cached tokens. At 8,192 tokens the newer build ranged from 0.61× to 1.60×, so there is no clear winner. These measurements predate [automatic backend selection](HARDWARE.md#automatic-selection).

For the separate generation study, replies spanned 39–637 tokens overall and 39–598 on PyTorch. The original route counts covered the first request. Across 40 runs per mode on 2.15.0 the reporter counted 197,640 Metal GQA calls per mode, with 1,800 KV reservations and 195,840 KV reuses in compiler mode.

### Local reproduction on M5

The [recorded checks](../../evidence/community/issues/qwen3-vl-8b.json) used Qwen3-VL-8B-Instruct in text-only mode, Transformers 4.57.3, the first 6,000 characters of its model card, 1,601 prompt tokens, and 16 greedy output tokens. All twelve prefill cases passed in every run. The 15 decode steps each performed 36 attention calls. For each call we independently calculated grouped attention in FP64 on CPU using the actual inputs. Nonfinite outputs or relative L2 error above 5% fail the check. Each column below is a fresh process. The audits include CPU copies and are unsuitable for timing.

| Implementation | Failures, run 1 | Failures, run 2 |
| --- | ---: | ---: |
| Native PyTorch 2.9.1 | 540/540 | 540/540 |
| MetalPort on PyTorch 2.9.1 | 0/540 | 0/540 |
| Native PyTorch 2.15.0 | 0/540 | 0/540 |

Both MetalPort runs used the dense Metal GQA kernel on every decode call. Their 16 IDs matched the recorded native 2.15.0 sequence exactly. Native 2.9.1 repeated punctuation. The maximum relative error was 0.189% for MetalPort and 0.258% for native 2.15.0. The M5 audit covers these two native builds. The broader version sweep above was on M4 Pro.

The test requires about 17.6 GB of model files. Our 32 GB M5 used MPS high and low watermark ratios of 1.0 and 0.82. The reporter used 0.5 and 0.4 on a 64 GB Mac. Use a fresh environment per PyTorch build with the matching torchvision if installed. Run each command independently. The native command exits nonzero on a bad result. Only the explicit download command accesses the model host.

```sh
python -m pip install 'transformers==4.57.3' 'accelerate==1.11.0' .
hf download Qwen/Qwen3-VL-8B-Instruct --revision 0c351dd01ed87e9c1b53cbc748cba10e6187ff3b --local-dir .cache/qwen-vl
export PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1 PYTHONPATH=.
python benchmarks/community/causal_check.py --model .cache/qwen-vl
python benchmarks/community/causal_check.py --model .cache/qwen-vl --metalport
```

The standalone probe patches SDPA only during generation in its own process. It records shapes, errors, generated token IDs and dispatch counts. The prompt is public. No activations or weights are saved.
