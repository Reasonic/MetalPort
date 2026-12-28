# Apple silicon hardware validation

MetalPort tests the GPU in the current process. The chip label appears in the report and never qualifies a Mac for a faster attention, projection or FastWan rotary path. This table separates tests on physical machines from open requests for hardware coverage.

| Apple silicon | Physical evidence | Current device checks |
| --- | --- | --- |
| M1 family | Awaiting a report | Pending |
| M2, 16 GB | [Compatibility and kernel tests](../field/two_devices/M2.md) | Pending |
| Other M2 variants | Awaiting a report | Pending |
| M3 family | Awaiting a report | Pending |
| M4 base and Max | Awaiting a report | Pending |
| M4 Pro | [16-core attention](REPORTS.md#m4-pro-timings-and-bf16-decode) and [20-core FastWan](REPORTS.md#m5-ultra-and-fastwan-rotary-validation) on earlier builds | Pending |
| M5, 10 GPU cores | [PyTorch 2.9.1](../../evidence/community/selection/m5.md) and [2.14.0](../../evidence/community/selection/m5-2.14.0.md) | 29/29 on each |
| M5, 10 GPU cores | [PyTorch 2.15.0](../../evidence/community/selection/m5-2.15.0.md) | 28/29. Packed projection rejected, native fallback verified |
| Other M5 variants | [Earlier community reports](REPORTS.md) | Pending |

Tests that simulate names exercise the selection policy only. A successful report applies to that GPU, OS and software combination. Variants with different core counts or memory may make different choices.

## Test your Mac

From the repository root, activate a Python 3.11+ environment and run the following commands. The optional MLX extra enables the final rotary test. No model files are needed.

```sh
python -m pip install 'torch==2.9.1' '.[mlx]'
python -m metalport benchmark --validate-hardware --output my-mac.json
python benchmarks/community/compare.py my-mac.json
python benchmarks/community/matrix.py my-mac.json
```

PyTorch 2.14.0 and 2.15.0 also have bundled references. For a PyTorch-only run install `.` in place of `.[mlx]`. Missing MLX appears as a skipped check. The matrix accepts several space-separated JSON files, keeps reports separate and leaves unmeasured base chips pending. The comparison requires a matching runtime hash, PyTorch version and tuning policy.

The benchmark writes JSON and Markdown locally. To contribute a result, attach both to a [GitHub issue](https://github.com/Reasonic/MetalPort/issues/new) and include power mode and any background GPU work. No data is uploaded automatically.

## What gets checked

The benchmark runs three FP32 operations and three FP16 grouped attention cases with CPU checks. It then records 29 additional checks in `validation`.

* **24 tiled attention checks** cover FP32, FP16 and BF16 at widths 32 and 64, each with plain, windowed, masked and sparse layouts. They check a known lane permutation exactly and compare softmax results with CPU FP64. The relative L2 limits are 0.00001 for FP32, 0.001 for FP16 and 0.004 for BF16. Unmasked tiled attention stays opt-in because it can round differently.
* **Two cache checks** compare rotary append results and the contents of both caches bit for bit using private FP16 and FP32 buffers.
* **Two projection and decoder checks** exercise repeated packed weights and FP32 normalization and rotation on new inputs.
* **One optional FastWan check** verifies the FP16 bits at 1, 144, 8,184 and 8,192 rows. A pass establishes compatibility for this probe. See [paired renders](REPORTS.md#m5-ultra-and-fastwan-rotary-validation) for full-video comparisons.

For native BF16 language-model correctness, run the separate [Qwen3-VL audit](REPORTS.md#local-reproduction-on-m5). The synthetic suite cannot certify a whole model.

## Automatic selection

For eligible operations, MetalPort times the local alternatives in alternating order. It checks finite, bit-identical results before timing, on sampled outputs during timing and again before switching. A candidate must achieve at least **1.05×** the reference speed by median time and win **8 of 10** paired rounds. Failed or noisy trials keep the reference. Short kernels run in small bursts per synchronization. The calibration adds first-use latency and the benchmark's warm medians exclude it.

| Operation | Choices |
| --- | --- |
| Unmasked dense FP32 on PyTorch 2.9.x | Native SDPA or split matmul and softmax. Other builds retain native rounding. |
| Single-query grouped decode | Compatible divisors of the KV group for sharing reads. Each head keeps its own reduction order. Nearby cache lengths share a decision within a power-of-two interval bucket. |
| Masked grouped decode | Metal or native MPS on stable PyTorch 2.x builds from 2.11.0. The candidate must also match on an independent seeded input. |
| Explicit `--pack-linear` | 64, 128 or 256 threads for the same lossless packed projection. Every new weight version still requires an exact storage and projection check. |
| Matched decoder functions under `--compiler --pack-linear` | Standard PyTorch or fused FP32 normalization and rotary kernels. |
| FastWan dense rotary | Separate MLX operations or fused RMS normalization and rotation. The speed test uses 8,192 rows. End-to-end video speed can still vary. |

The backend comparison covers contiguous batched FP16/BF16 grouped queries with 1–8 query tokens, 1,024–32,768 cached tokens, equal widths of 64, 96 or 128, default scaling and a shared 2D boolean mask. It requires zero storage offsets, a single scratch tile and at most 128 MiB for expanded native keys and values. Decisions are specific to the exact shape, dtype and Metal tile. Unmasked decode remains on Metal. The [Qwen audit](REPORTS.md#local-reproduction-on-m5) explicitly disables tuning in MetalPort mode to check the Metal implementation.

The JSON field `kernel_choices` shows the reference, selection, median milliseconds and any rejections. A process caches up to 64 decisions without holding activations or model weights. Restart to recalibrate. Set `METALPORT_AUTOTUNE=0` before launch to skip timing and use the reference choices. Existing explicit options keep their own checks. Stateful cache writes are tested on scratch buffers. Specialized H3 kernels retain their separate hardware restrictions.
