# Unsloth Python inference on Apple Silicon

[Evidence](../../evidence/round73/results.json) · [Runner](generate.py)

Keep the [round 72](../round72/README.md) wheel, test logs and Qwen weights. Use its runtime in .cache/round73/before/metalport and the same base Python with MLX 0.32.5 and Transformers 4.57.3. Only the supplemental packages go into a local target.

```sh
set -e
mkdir -p .cache/round73 outputs/round73 evidence/round73
cp .cache/round72/unsloth.whl .cache/round72/unsloth-2026.12.9-py3-none-any.whl
python -m pip install --no-deps --only-binary=:all: --target .cache/round73/lib .cache/round72/unsloth-2026.12.9-py3-none-any.whl unsloth_zoo==2026.12.7 mlx-lm==0.32.2
export PYTHONPATH=.:.cache/round73/lib:.cache/wan-mlx:.cache/t2v-env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 PIP_NO_INDEX=1
export UNSLOTH_DISABLE_STATISTICS=1 UNSLOTH_DISABLE_AUTO_UPDATES=1 UNSLOTH_COMPILE_LOCATION=.cache/round73/kernels PYTORCH_ENABLE_MPS_FALLBACK=0 TOKENIZERS_PARALLELISM=false
for mode in unsloth mlx source dynamic; do
    python -B validation/round73/generate.py "$mode"
done
python -B validation/round73/score.py
```

The direct control uses mlx_lm.load. All other paths use FastLanguageModel.from_pretrained and for_inference before calling the same MLX greedy decoder. The score checks the model type, 290 FP32 parameters, device, digest and eight generated IDs. No CUDA translations should occur.
