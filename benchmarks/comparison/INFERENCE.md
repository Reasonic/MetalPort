# Local inference comparisons

[Latest results against other engines](../../docs/INFERENCE_COMPARISONS.md) · [MetalPort engine plan](../../docs/INFERENCE_PLAN.md) · [Layer experiment](../../validation/rust_layer/README.md)

| Candidate | Question | Status |
| --- | --- | --- |
| Optimized llama.cpp b13044 | How much can a different Metal command schedule save at identical precision? | Resident layer control |
| [Inferrax](https://github.com/erfanzar/inferrax) | How sensitive is Qwen4 to expert residency? | [Base M5 measurements](../../docs/INFERRAX_M5.md). Other families untested |
| Native MLX | How does the runtime compare on identical weights? | [4-bit checkpoint control](../../docs/INFERRAX_M5.md) |

[Splash 1.9.1 dense projection study](../../docs/SPLASH_DENSE.md)

**Required model coverage** includes Qwen4 and [Muse Glimmer 1.5 30B](../../docs/INFERENCE_PLAN.md#muse-glimmer-15). The [first Muse results on the M5](../../docs/INFERENCE_COMPARISONS.md#muse-glimmer-15-30b) are in. The full comparison with five pairs per workload is still open. Keep its results separate from Qwen4 when preparing public comparisons.

## Reproduce the short Qwen4 comparison

Use a trusted [Inferrax checkout at 73e8659](https://github.com/erfanzar/inferrax/tree/73e865941808c9824c820388ad6aa9ae50ac0fb4) and a verified, immutable [4-bit model directory](https://huggingface.co/lmstudio-community/Qwen4-35B-A3B-MLX-4bit/tree/6a3a6ed7b4200b658fb10b690d869272e93cb598). Set `IR` and `MODEL` to their absolute paths. Run from this repository with an idle GPU. Use a disposable checkout and a fresh output directory. The MLX driver needs write access beside the weights for a temporary hard-linked model view. See the [local report](../../docs/INFERRAX_M5.md) for versions.

```bash
set -e
bench=benchmarks/comparison
out=.cache/short-ids
tok="$MODEL/tokenizer.json"
mkdir -p "$IR/examples"
cp "$bench/inferrax_ids.rs" "$IR/examples/bench_ids.rs"
(cd "$IR" && cargo build --locked --release --example bench_ids)
names=$(python "$bench/short_ids.py" "$IR" "$tok" "$out")
read -ra cases <<< "$names"
for gib in 8 12 16; do
    BENCH_EXPERT_MIB=$((gib * 1024)) "$IR/target/release/examples/bench_ids" \
        "$MODEL" "$out/warm.json" "${cases[@]}" > "$out/warmir$gib.jsonl"
    python "$bench/short_ids.py" "$IR" "$tok" "$out" --ingest "warmir$gib"
done
BENCH_MLX_EXPERT_MIB=8192 python "$bench/mlx_ids.py" "$MODEL" "$out/warm.json" "${cases[@]}" > "$out/warmmlx.jsonl"
python "$bench/short_ids.py" "$IR" "$tok" "$out" --ingest warmmlx
python "$bench/compare_ids.py" "$out" "$tok" "$out/results.json"
```

Each process handles a disjoint warmup, then six requests per prompt. The report drops the first of each six and prints complete sample count, median first-token seconds, input tokens per first-token second, generation tokens/s and total seconds. The 16 GiB cache is optional and can cause memory pressure. Run only sizes that fit. The output directory includes token IDs, so keep it private. Only `results.json` omits the prompt and answer tokens.

With `BENCH_MLX_EXPERT_MIB=8192`, the MLX driver uses mlx-vlm's expert offload and writes a temporary repack beside the weights. Allow approximately 25 GB there. Omit the variable to test resident MLX in a **separate** output directory on machines with enough memory.

## Protocol for publishing comparisons

[Dense projection techniques, supported paths and proposed tests](../../docs/INFERRAX_DENSE.md)

Start with the ordinary greedy path. Disable speculative and draft decoding, reload quantization and cache reuse. Record the engine revision, actual Metal path, machine, OS, checkpoint hashes, context and active settings. Check the [upstream benchmarks](https://github.com/erfanzar/inferrax/blob/main/BENCHMARKS.md) for methodology. Their M5 Max figures are external context only.

1. Verify all checkpoint hashes locally. Run `inferrax inspect /path/to/mlx` and confirm the installed version accepts **every** quantization mode in this pack. Our Qwen4 directory has ten shards and per-tensor overrides spanning 3–8 bits. Reject silent requantization. Repeat on a second supported model family before generalizing.
2. Prepare paired inputs with Python and the `tokenizers` package. The local fixture JSON maps case names to `text`, `ids`, `sha256` of the compact JSON ID array and optional `expected`. Keep prompts, answers and output local.

   ```sh
   python benchmarks/comparison/inferrax.py /path/to/mlx cases.json paired.json
   ```

   The preflight checks shard presence, metadata and tokenization. It does not validate tensor contents or engine support. Of 17 local fixtures including warmup, 14 preserved the original IDs. Text produced 32,767 IDs for code32 and extract32, and 4,095 for extract4. Rerun **both** sides using the paired IDs. Never reuse old timings for these cases.
3. Use the raw `/v1/completions` endpoint with the served model ID and the generated request. Skip chat templates. Confirm actual input IDs on both engines and zero cached tokens, or mark the pair unverified. Reset context between requests. Use fresh processes if needed, warm with a disjoint prompt, keep weights resident and run one engine at a time.
4. Alternate order for at least five pairs. Record time to first nonempty text, completion wall time, generated tokens, finish reason, peak physical footprint and swap. Report steady generation rate only with token-level timestamps. Track prompt throughput separately if both engines expose prefill time. Separate early stops. Compare complete answers, exact JSON checks, and first divergence. Retain failures.
5. Compare Inferrax and MLX on identical SafeTensors. MetalPort currently uses GGUF for this workload. Label mixed-checkpoint runs as product tests and keep them out of same-weight speedup claims. Keep whole-request data separate from the isolated layer experiment.
