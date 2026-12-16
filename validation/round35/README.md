# Three weight-only INT4 layouts

[Measured data](../../evidence/round35/results.json) · [CPU decoders](control.py) · [Invalid layouts and reordered groups](../../tests/test_packed_int4.py)

Use `.cache/round35` for these files. Download only model.safetensors and config.json from [Qwen GPTQ](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GPTQ-Int4/tree/c34a4a91629f09f73a285f32dbd26106b033c654) and [Qwen AWQ](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-AWQ/tree/db09cd27ead7fee40cdee309693cf83601b9c899). Name them `gptq.safetensors`, `config-GPTQ-Int4.json`, `awq.safetensors` and `config-AWQ.json`. Use [AutoGPTQ v0.7.1](https://raw.githubusercontent.com/AutoGPTQ/AutoGPTQ/v0.7.1/auto_gptq/nn_modules/qlinear/qlinear_cuda.py) as gptq.py, [AutoAWQ v0.2.9](https://raw.githubusercontent.com/casper-hansen/AutoAWQ/v0.2.9/awq/modules/linear/gemm.py) as awq.py and [Marlin](https://raw.githubusercontent.com/IST-DASLab/marlin/1f25790bdd49fba53106164a24666dade68d7c90/marlin/__init__.py) as marlin.py. See the [hash list](control.py). The two packed checkpoints match their upstream LFS SHA-256 values.

Reuse the [round 22](../round22/README.md) Qwen tokenizer and pretrained dense weights. Historical scoring expects the [round 34](../../evidence/round34/results.json) package in `.cache/round35/before/metalport`. No remote model code is executed. The isolated pack step extracts only the reviewed Marlin permutation and layer code. Each generated Marlin file includes a separate dense reference for comparison. The GPTQ and AWQ models use the original Transformers decoder with strict parameter loading after explicit unpacking. All inference uses FP32. The five calls per prompt exclude setup. Generation uses eight greedy tokens without a cache.

```sh
mkdir -p evidence/round35 outputs/round35
export PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1
python -B validation/round35/run.py pack
for mode in cpu source dynamic; do
  for fmt in gptq awq; do
    python -B validation/round35/run.py "$mode" "$fmt"
  done
done
for mode in source dynamic; do
  python -B validation/round35/run.py "$mode" marlin
done
PYTHONPATH=.cache/wan-mlx:.cache/t2v-env:. python -B -m unittest discover -s tests -v > outputs/round35/tests.log 2>&1
python -B validation/round35/score.py
```
