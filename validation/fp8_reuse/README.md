# Reusing FP8 weights and activations on Apple M2 and M5

MetalPort’s opt-in [Metal implementation](../../metalport/packed_reuse.metal) decodes a block of FP8 weights once for up to four inputs. Each pair of output rows shares the input loads. The two rows use the same 128-row scale block. A partial tile duplicates the last valid input and discards the extra output. A single input or an odd number of output rows uses the original kernel. The accumulation order for each FP32 dot product stays fixed.

Use `projection(x, reuse=True)` on a `BlockFP8Linear` or `expert(x, reuse=True)` on a `PackedGatedMLP`. Set `reuse_fp8=True` on a packed SwiGLU `ExpertBank` or `load_expert_block` to enable it for routed calls. These controls default to off.

## Results

Both models use actual checkpoint weights with generated FP32 inputs. The isolated tests measure layer 0's 7,168 → 1,536 query projection and layer 3's expert 254, which was selected in a prior BOS run. The expert includes gate, up, SiLU, multiplication and down projection, with 2,048 intermediate channels. The tests exclude the router, weight loading, other experts, transfers between computers and the rest of each model. The DeepSeek streaming decoder uses a separate BF16 path. Qwen4 GGUF uses different weight formats.

Median milliseconds per call on the same M2 with 16 GB and PyTorch 2.14.0. Each row uses twelve alternating pairs with resident weights. Speedup divides the two medians.

| Checkpoint | Inputs | Dense control → reuse | Speedup | Expert control → reuse | Speedup |
|---|---:|---:|---:|---:|---:|
| [DeepSeek-R1](../../evidence/engine/fp8-reuse/r1-torch-2.14.0.json) | 4 | 0.501 → 0.247 | 2.03× | 1.981 → 0.877 | 2.26× |
| DeepSeek-R1 | 32 | 3.459 → 1.441 | 2.40× | 14.680 → 5.756 | 2.55× |
| [DeepSeek-V3](../../evidence/engine/fp8-reuse/v3-torch-2.14.0.json) | 4 | 0.504 → 0.249 | 2.02× | 1.981 → 0.881 | 2.25× |
| DeepSeek-V3 | 32 | 3.635 → 1.432 | 2.54× | 14.667 → 5.751 | 2.55× |
| [DeepSeek-R1 extended test](../../evidence/engine/fp8-reuse/r1-long-torch-2.14.0.json) | 2,048 | 217.040 → 87.674 | 2.48× | 923.195 → 357.290 | 2.58× |

The [R1](../../evidence/engine/fp8-reuse/r1-torch-2.9.1.json) and [V3](../../evidence/engine/fp8-reuse/v3-torch-2.9.1.json) runs on PyTorch 2.9.1 also won all twelve pairs at every tested multi-input size. The panel covered 1, 2, 3, 4, 5, 7, 8, 16 and 32 vectors. Across 72 cases, every checked output matched the original Metal result byte for byte. The maximum relative L2 error against the RTX 4070 Laptop GPU FP32 reference was below 6.7 × 10⁻⁷. The 4070 supplied an independent numerical reference with TF32 disabled. All timing comparisons are between the two Metal paths.

The trial with just weight reuse saved less time. Expanding to sixteen accumulators per lane made the 32-input R1 expert slower than the control. The selected kernel caps that count at eight. More rows per threadgroup did not show a consistent improvement.

The extended R1 run added 64, 128, 512 and 2,048 input vectors on PyTorch 2.14.0. Both operations won all twelve pairs at each size, matched the original Metal outputs bit for bit and stayed within 1.24 × 10⁻⁶ relative L2 of CUDA. The 2,048-vector expert test sends every vector to the same expert. Real routing spreads the load across many experts, so the 64-vector case (30.94 → 11.46 ms) is also relevant. The result excludes routing and expert-cache misses.

## M5 replication

On the 10-core M5 with 32 GB, the same two operations ran **3.34× and 3.84× faster** at 2,048 inputs. On the M2 those speedups were 2.48× and 2.58×. Each speedup compares reuse with the original Metal kernel on that Mac. These are resident operations with generated inputs. They do not measure generation speed or any change of quantization.

| Checkpoint | Inputs | Dense control → reuse (ms) | Speedup | Expert control → reuse (ms) | Speedup |
|---|---:|---:|---:|---:|---:|
| [R1](../../evidence/engine/fp8-reuse/m5-r1-match-214.json) | 4 | 0.320 → 0.121 | 2.64× | 1.399 → 0.446 | 3.14× |
| R1 | 32 | 2.297 → 0.647 | 3.55× | 10.632 → 2.698 | 3.94× |
| [V3](../../evidence/engine/fp8-reuse/m5-v3-match-214.json) | 4 | 0.321 → 0.124 | 2.58× | 1.471 → 0.455 | 3.23× |
| V3 | 32 | 2.254 → 0.640 | 3.52× | 10.524 → 2.700 | 3.90× |
| [R1 extended](../../evidence/engine/fp8-reuse/m5-r1-long-214.json) | 64 | 4.503 → 1.386 | 3.25× | 21.198 → 5.432 | 3.90× |
| R1 extended | 2,048 | 143.577 → 43.021 | 3.34× | 691.036 → 179.832 | 3.84× |

The table uses PyTorch 2.14.0. Including the short [R1](../../evidence/engine/fp8-reuse/m5-r1-match-29.json) and [V3](../../evidence/engine/fp8-reuse/m5-v3-match-29.json) tests on 2.9.1, all 72 multi-input cases won all 12 pairs. The eight single-input cases use the same kernel on both sides. All 80 cases passed byte equality on M5 and stayed below 1.24 × 10⁻⁶ relative L2 error against the retained RTX 4070 Laptop reference.

The fixture and activation hashes matched M2 for every case. Across chips, all 40 dense outputs matched exactly. All 40 expert outputs differed slightly between the M2 and M5 even on the control path, with relative L2 below 9.84 × 10⁻⁸. Reuse preserved each device's own results.

## Reproduction

Start in the repository root with a locked local [R1 cache](../../benchmarks/field/R1.md) or [V3 cache](../../benchmarks/field/STREAMING.md). The extractor reads only existing ranges. Keep the generated weights private. Transfer the same fixture to the reference device. Run each measurement on the named machine and collect both pairs of JSON and NPZ files in the same folder for verification.

```sh
python -m validation.fp8_reuse.fixture "$CACHE" fixture.npz --model r1
PYTORCH_ENABLE_MPS_FALLBACK=0 python -m validation.fp8_reuse.measure mps fixture.npz mac
python -m validation.fp8_reuse.measure cuda fixture.npz cuda
python -m validation.fp8_reuse.verify mac cuda verified.json
```

A timing sample includes synchronized execution of four dense or two expert calls. The script hashes the last output in each timed group outside the clock. We discarded the original cross-device comparison because matching Torch seeds produced different input hashes. The final harness draws integers with NumPy PCG64 and scales by an exact power of two. The verifier rejects different checkpoint, fixture and activation hashes.

For the extended test, append `--long` to both measurement commands and use different output prefixes. Each timing sample in that test includes one synchronized call.
