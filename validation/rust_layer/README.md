# Rust and Metal single-layer experiment

[Inference plan](../../docs/INFERENCE_PLAN.md) · [Earlier GPU profile](../../docs/COMPONENT_PROFILE.md) · [Inferrax and other whole-request comparisons](../../benchmarks/comparison/INFERENCE.md)

The question is how much time a reusable Rust command plan saves when the GPU math stays fixed. The control runs a resident graph through the optimized llama.cpp b13044 GGML Metal backend. Rust builds the same graph via the C ABI, borrows its buffers and compiled pipelines and captures one lowering through an Objective-C++ adapter. A warmed Rust call encodes and submits Metal commands directly. Setup still requires the pinned GGML implementation. This is an experimental scheduler, with no changes to the inference defaults.

## Results on the 10-core Apple M5

On macOS 26.6.2 with 32 GB of memory, **all 15 cases matched the control byte for byte**. That covers 1,120 timed Rust executions and 480 timed control executions. The lowest four-position cosine against independent math was 0.9999999990. See the [original paired times, weight hashes and quality gates](../../evidence/engine/rust-layer.json).

**Keep the existing backend.** Replay alone cleared the speed screen in zero cases. The fused path cleared it twice, both on SmolLM2. At 512 and 2,048 positions it won 31 of 32 rounds each. Compared with compact replay, adding the K/V kernel alone saved a paired median of 4.12% and 3.81% respectively. Qwen2.5 has fewer K/V channels and a much wider feed-forward block. The same fusion saved less of the overall layer time.

The profiled Qwen4 projection used the optimized Q5_K team kernel at four positions and the tensor kernel at 2,048. Both paths issued a single dispatch. At 2,048 the median paired saving was just 0.155% with 0.54 percentage points of median absolute deviation. Further dense work should target the GPU kernel or combine adjacent operations before investing in a runtime replacement.

Median times below are **milliseconds per call**. Savings are medians of within-round percentages, so they can differ from ratios of column medians.

| Layer | Positions | GGML | Replay | Compact | Fused K/V | Fused saving vs GGML |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SmolLM2 | 4 | 0.4870 | 0.4914 | 0.5192 | 0.5128 | -1.321% |
| SmolLM2 | 17 | 0.6178 | 0.6019 | 0.6162 | 0.6066 | +4.044% |
| SmolLM2 | 128 | 0.7379 | 0.7180 | 0.7203 | 0.7031 | +4.365% |
| SmolLM2 | 512 | 1.6483 | 1.6317 | 1.6337 | 1.5577 | +5.322% |
| SmolLM2 | 2,048 | 7.4808 | 7.4468 | 7.4543 | 7.1300 | +4.432% |
| Qwen2.5 | 4 | 1.0157 | 1.0159 | 1.0013 | 1.0134 | +0.104% |
| Qwen2.5 | 17 | 1.5565 | 1.5603 | 1.5618 | 1.5485 | +0.728% |
| Qwen2.5 | 128 | 2.0346 | 2.0242 | 2.0168 | 1.9956 | +1.848% |
| Qwen2.5 | 512 | 5.6494 | 5.6448 | 5.6261 | 5.5892 | +1.157% |
| Qwen2.5 | 2,048 | 23.9171 | 24.3429 | 24.0758 | 23.7671 | +0.361% |

| Projection only | Positions | GGML | Replay | Replay saving vs GGML |
| --- | ---: | ---: | ---: | ---: |
| Qwen4 | 4 | 0.5260 | 0.5306 | -0.120% |
| Qwen4 | 17 | 0.7274 | 0.7181 | -0.572% |
| Qwen4 | 128 | 0.8126 | 0.7997 | +1.735% |
| Qwen4 | 512 | 2.4884 | 2.4885 | +0.278% |
| Qwen4 | 2,048 | 8.4195 | 8.4137 | +0.155% |

## Scope

| Fixture | Measured work | Precision and layout |
| --- | --- | --- |
| SmolLM2 360M | Layer 0, 960 channels, 2,560 FFN | Q8_0, 15 query and 5 KV heads, adjacent rotary pairs |
| Qwen2.5 1.5B Instruct | Layer 0, 1,536 channels, 8,960 FFN | Q5_K and Q6_K, 12 query and 2 KV heads, biased QKV, split-half RoPE |
| Qwen4 35B A3B | The profiled 2,048 → 12,288 QKV and gate projection alone | Original Q5_K rows, no recurrent or MoE block |

Each full layer runs pre-attention RMSNorm, QKV, RoPE, causal grouped-query flash attention, output projection, residual, second RMSNorm, gate and up, SwiGLU, down and residual. K/V use FP16 storage. The full layer reader rejects unsupported tensor sets, quantizations, windows and rotary scaling. Projections take any supported matrix name. The Qwen4 input uses embedding rows as a controlled stimulus and does not reconstruct its preceding operations.

- **ggml** runs the normal synchronous backend graph call on preallocated storage.
- **rust** replays one fixed plan and waits for its command buffer to complete.
- **rust_compact** removes repeated bindings and updates offsets where possible.
- **rust_kv** adds one custom Metal kernel to convert K and V together, replacing two casts. It preserves producer dependencies and inserts barriers around the new kernel.

The isolated projection compares only ggml and rust. The same GPU matrix kernel runs on both paths. Differences include submission, buffering and synchronization. They cannot be attributed to the programming language alone.

## Reproduce on an idle Apple Silicon Mac

Use trusted GGUF files, the same b13044 headers and optimized dylibs, Apple command line tools, Rust and Python with NumPy and the matching gguf-py. The adapter depends on internal GGML symbols. Build the [optimized backend](../../docs/NATIVE_ENGINE.md) first. Run from the repository root.

```sh
out=.cache/rust_layer
src=.cache/engine-v1/gates/source
libs=.cache/engine-v1/round5-control/packed
sh validation/rust_layer/build.sh "$src" "$libs"
rustc --edition=2021 --test validation/rust_layer/main.rs -o "$out/tests"
"$out/tests"
export PYTHONPATH="$src/gguf-py:${PYTHONPATH:-}"
python validation/rust_layer/prepare.py "$SMOL_GGUF" "$out/smol"
python validation/rust_layer/prepare.py "$QWEN25_GGUF" "$out/q25"
python validation/rust_layer/projection.py "$QWEN4_FIRST_SHARD" "$out/projection" blk.0.attn_qkv_gate.weight
python -m validation.rust_layer.run --rounds 32
python validation/rust_layer/report.py "$libs/libggml-metal.1.dylib" "$out/results.json" --device "$(sysctl -n machdep.cpu.brand_string)"
```

The local runner shares MetalPort's render monitor and lock. It requires the local improvement loop and its private guard files. On a separate idle development Mac without that coordinator, run the executable manually after checking for other jobs. Replace the runner line above with the following commands.

```sh
for n in 4 17 128 512 2048; do
  for m in smol q25 projection; do
    "$out/layer" "$out/$m" "$n" 32 > "$out/$m-$n.csv" 2> "$out/$m-$n.log" || exit 1
  done
done
```

## How to read the trial

Each shape starts at position zero with a fresh causal mask. Four positions do not measure cached decoding. Each plan is valid only for that shape, graph, device and buffer lifetime. Two deterministic sets of actual embedding rows alternate. Eight warmup rounds invalidate intermediate tensors. Before each trial the runner poisons the output, times from submit-path entry to synchronous completion, then reads back and compares **all** output bytes against the warmed control. Loading, plan preparation, input writes and readback are outside timing. Independent NumPy FP64 math with matching KV storage checks each four-position control (cosine above 0.9999).

The 32 matched rounds rotate order and input. Each backend occupies every slot equally. For a single projection the two backends alternate which goes first within each input. Report medians in microseconds and median paired time saving as a percentage of each round's control. Positive means faster. A candidate passes the exploratory screen if it wins a majority of rounds and its median saving exceeds both 3% and twice the median absolute deviation of paired savings. Require confirmation on both architectures and end-to-end quality checks before any rollout. A layer-level match cannot certify generated answers or predict whole-model tokens per second.
