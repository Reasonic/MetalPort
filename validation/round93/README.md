# Single-request attention and cached generation

Use the [round 92 runtime](../../evidence/round92/results.json) retained at .cache/round93/before/metalport, the [comparison checkouts](../round20/README.md) and the [Qwen weights](../round22/README.md). Run the following from the project root on MPS, each mode in its own process.

```sh
mkdir -p outputs/round93 evidence/round93
export PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1
PYTHONPATH=.cache/round93/before python -B validation/round93/measure.py before
for mode in source dynamic mpsify TorchDevice; do
    python -B validation/round93/measure.py "$mode"
done
for mode in source dynamic; do
    python -B validation/round93/grouped.py "$mode"
    python -B validation/round93/qwen.py "$mode"
done
PYTHONPATH=.cache/wan-mlx:.cache/t2v-env:. python -B -m unittest discover -s tests -v > outputs/round93/tests.log 2>&1
python -m pip wheel . --no-deps --no-build-isolation --no-index -w .cache/round93/package/wheels
python -B -m zipfile -e .cache/round93/package/wheels/metalport-*.whl .cache/round93/unpacked
PYTHONPATH=.cache/round93/unpacked:.cache/wan-mlx:.cache/t2v-env:. python -B -P -c '
import pathlib, metalport, unittest
assert pathlib.Path(metalport.__file__).resolve().parent == pathlib.Path(".cache/round93/unpacked/metalport").resolve()
result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.discover("tests"))
raise SystemExit(not result.wasSuccessful())
' > outputs/round93/wheel-tests.log 2>&1
python -B validation/round93/score.py
```

[Operator checks](measure.py) compare both KV layouts and three dtypes with independent CPU double precision. Shapes list query length, KV length, query heads, KV heads, QK width and V width. HND cases combine Llama rotary positions, a sliding left bound and softcap. Masked cases include an empty row. Each case measures one first call and six warmed synchronized calls. Competitor checks exercise the same imports.

[Generation](qwen.py) registers a [test-only attention callback](caller93.py) through Transformers. It runs the pretrained model with a fresh cache on each trial, one prefill and seven incremental calls. Compare every generated ID and the complete logits of all eight positions with SDPA. Setup and first calls are separate from four alternating synchronized runs. This checks transfer through the real model, without running an unmodified FlashInfer application.
