# Generated PyTorch bindings

[Raw trials](../../evidence/round33/results.json) · [Synthetic inputs](fixtures.py) · [Rejections](../../tests/test_generated_binding.py)

Use the [previous snapshot](../../evidence/round32/results.json) at `.cache/round33/before/metalport`, the optional cuda-source dependencies and [earlier loader caches](../round25/README.md). Each timed block alternates native tensor operations and compiled code for eight calls after warmup. Both paths allocate the returned output. A separate test verifies earlier binding signatures. The scorer pins the test count.

```sh
mkdir -p outputs/round33 evidence/round33
export PYTORCH_ENABLE_MPS_FALLBACK=0
PYTHONPATH=.cache/round33/before python -B validation/round33/measure.py before
for mode in source dynamic; do
  PYTHONPATH=. python -B validation/round33/measure.py "$mode"
  PYTHONPATH=.:validation/round25 python -B -P -c 'import json,sys,loaders; r=loaders.run(sys.argv[1]); (loaders.ROOT/f"outputs/round33/loaders-{sys.argv[1]}.json").write_text(json.dumps(r,indent=2))' "$mode"
done
PYTHONPATH=.cache/wan-mlx:.cache/t2v-env:. python -B -m unittest discover -s tests -v > outputs/round33/tests.log 2>&1
python -B validation/round33/score.py
```
