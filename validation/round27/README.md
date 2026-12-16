# Explicit FP8 storage and BF16

Reuse the [round 22](../round22/README.md) MiniLM and Qwen caches. The probes verify the original hashes, write separate query-only safetensors and leave the models on disk intact. Run from the workspace root on MPS. Save the [round 26](../../evidence/round26/results.json) module snapshot under `.cache/round27/before/metalport` for historical scoring.

```sh
mkdir -p .cache/round27 outputs/round27 evidence/round27
export PYTORCH_ENABLE_MPS_FALLBACK=0 PYTHONPATH=.:validation/round27 HF_HUB_OFFLINE=1
for mode in source dynamic; do
  python -B -P validation/round27/numeric.py "$mode"
  for model in qwen minilm; do
    for kind in fp8 bf16; do
      python -B -P validation/round27/check.py "$model" "$mode" "$kind"
    done
  done
done
python -B validation/round20/run.py precision27:depth,dino:source,dynamic
python -B validation/round21/run.py precision27:quant:source,dynamic
PYTHONPATH=.cache/wan-mlx:.cache/t2v-env:. python -B -m unittest discover -s tests -v > outputs/round27/tests.log 2>&1
python -B validation/round27/score.py
```

[Evidence](../../evidence/round27/results.json) includes per-input results and timings. The scorer expects the historical test count and prior reference files. FP8 timing includes assigning the predecoded parameters. BF16 timing compares FP32, native MPS autocast and redirected CUDA autocast in that order in the arrays. The explicit attention probe uses a separate adapter. No native FP8 speed claim follows from decoding weights.
