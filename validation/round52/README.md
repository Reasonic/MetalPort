# Single-request attention and cached generation

Use the [round 50 runtime](../../evidence/round50/results.json) retained at .cache/round52/before/metalport through round 51, the [comparison checkouts](../round20/README.md) and the [Qwen weights](../round22/README.md). Run the following from the project root on MPS, each mode in its own process.

```sh
mkdir -p outputs/round52 evidence/round52
export PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1
PYTHONPATH=.cache/round52/before python -B validation/round52/measure.py before
for mode in source dynamic mpsify TorchDevice; do
    python -B validation/round52/measure.py "$mode"
done
for mode in source dynamic; do
    python -B validation/round52/qwen.py "$mode"
done
PYTHONPATH=.cache/wan-mlx:.cache/t2v-env:. python -B -m unittest discover -s tests -v > outputs/round52/tests.log 2>&1
python -B validation/round52/score.py
```

[Operator checks](measure.py) compare both KV layouts and three dtypes with independent CPU double precision. Shapes list query length, KV length, query heads, KV heads, QK width and V width. HND cases combine Llama rotary positions, a sliding left bound and softcap. Masked cases include an empty row. Each case measures one first call and six warmed synchronized calls. Competitor checks exercise the same imports.

[Generation](qwen.py) registers a [test-only attention callback](caller52.py) through Transformers. It runs the pretrained model with a fresh cache on each trial, one prefill and seven incremental calls. Compare every generated ID and the complete logits of all eight positions with SDPA. Setup and first calls are separate from four alternating synchronized runs. This checks transfer through the real model, without running an unmodified FlashInfer application.
