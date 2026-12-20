# Counters, pipelined products and local collectives

MetalPort executed **36 previously rejected Triton exports** on an Apple M5. For every configuration, the tests compared products against CPU float64 and verified that bad launches left the destination and its surrounding storage unchanged. These are correctness checks. They do not measure copy overlap or throughput.

The [recorded runs](../../evidence/field/transfers) used macOS 26.6.2 with PyTorch 2.9.1 and 2.14.0, with implicit MPS fallback disabled. Both builds used the same seeds. Totals include both builds. Each suite records the digest of its tested runtime. Run `python -m benchmarks.field.verify_transfers` from the checkout to audit the saved counts, configurations, hashes and error bounds without a GPU.

## CUDA counters and PTX atomics

- **176,782,080 returned words** across CUDA source, CuPy RawKernel and textual PTX. The CPU oracle checks the sorted sequence of previous values for each bank and the final word, allowing concurrent lanes to acquire tickets in any order. Every one of 393,216 short destinations was rejected with both buffers restored.
- Another 262,144 C++ wrapper calls used int32 tensor storage with checked unsigned pointer casts. These tests check counts. The wrappers discard the previous word.
- The compiler now handles global and shared wrapping increment and decrement. It retries weak compare-and-swap with a bounded failure path. The [tests](../../tests/test_counters.py) cover the all-ones limit, signed and unsigned PTX comparisons, bit operations and rejected storage uses. Global counters require exclusive atomic access. The PTX path accepts the reviewed relaxed 32-bit spellings.

## Triton copies

The [producer](tiles/export.py) uses upstream Triton 3.5.1, 1–4 warps, 2–4 stages and six shapes with FP16 and BF16 inputs. Explicit alignment attributes are checked at launch. A caller using `compile_triton` can pass `divisible_by_16=("A", "B", "K")` for this example. The names refer to 16-byte tensor offsets and integer values divisible by 16.

- 221,184 products used query projection weight slices from the [pinned Qwen2.5, Qwen3 and Gemma 3 checkpoints](CACHE_LAYOUTS.md) with random activations. Worst relative L2 error was 6.713 × 10⁻⁷ against a limit of 10⁻⁶. Another 73,728 integer-valued products matched exactly. These are layer tests.
- All 294,912 invalid launches were rejected. Tests cover short sources, misaligned views and invalid scalar alignment.
- MetalPort finishes the upstream global-to-shared copy before the lane continues. Zero-byte copies fill the destination with zeros. The compiler retains CTA barriers. Packed storage supports up to 23,040 logical scratch bytes with initialization tracking. The largest tested product used 18,432 bytes. Unrestricted PTX, arbitrary copy sizes and hardware-asynchronous scheduling remain outside this path.

## Local Gloo ranks

Two MPS workers and four alternating CPU/MPS workers shared **one physical GPU**. Packed calls validate tensor lists and peer layouts before submitting data. Disjoint slices of the same allocation are allowed. Reductions support products and floating averages with FP32 accumulation for FP16 and BF16. The bridge also accepts an explicit default world group and relative roots on that group.

The [packed](coalesced.py) and [rooted](root_collectives.py) tests passed 233,472 collective calls, counting each collective once across its ranks. All 72 deliberately invalid calls were followed by a successful recovery. An additional [exchange suite](exchanges.py) passed 16,386 calls. Calls are synchronous and stage through host memory. Independent GPUs, NCCL transport and asynchronous progress remain unverified.

## Reproduce

Use a trusted checkout with the compiler dependencies and the same weight files as the [projection tests](CACHE_LAYOUTS.md). Run the export step in a Linux environment with Triton 3.5.1. Copy only your trusted exports back to the Mac.

```sh
mkdir -p /tmp/metalport-tiles
cp metalport/compiler/triton_export.py benchmarks/field/tiles/*.py /tmp/metalport-tiles/
(cd /tmp/metalport-tiles && python export.py)
```

Run the following on the Mac for each PyTorch environment, using a fresh output directory each time. The export directory must contain all 36 JSON files.

```sh
export PYTORCH_ENABLE_MPS_FALLBACK=0 GLOO_SOCKET_IFNAME=lo0
python -m benchmarks.field.counters counter.json --seed 20330005 --repeat 32768
python -m benchmarks.field.tile_run /tmp/metalport-tiles tiles.json --count 4096
python -m benchmarks.field.root_collectives mps.json --seed 20510000 --world 2 --coalesced --device mps --count 4096
python -m benchmarks.field.root_collectives mixed.json --seed 20510000 --world 4 --coalesced --device mixed --count 8192
python -m benchmarks.field.root_collectives roots.json --seed 20510000 --world 4 --device mixed --count 2048
python -m benchmarks.field.exchanges exchange.json --seed 20510000 --world 4 --count 2048
```
