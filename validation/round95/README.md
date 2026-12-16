# Gloo sharding across all Qwen feed-forward layers

Use the [round 59 setup](../round59/README.md) with the [Qwen checkpoint](../round22/README.md) and the previous runtime in .cache/round95/before/metalport. Native MPS runs first. Its weights are released before loading the split model. The test creates the full model on CPU and replaces every gated MLP before moving the other tensors to MPS. Measurements cover the MPS live allocation at the end of setup. Attention stays on rank zero. Two local processes use loopback. Each process rejects different layer order, different counts, a missing file, mismatched forward order and stale access.

```sh
set -e
mkdir -p .cache/round95 outputs/round95 evidence/round95
export PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1 GLOO_SOCKET_IFNAME=lo0
PYTHONPATH=.cache/round95/before python -B validation/round95/before.py
for mode in source dynamic; do python -B validation/round95/generate.py "$mode"; done
PYTHONPATH=.cache/wan-mlx:.cache/t2v-env:. python -B -m unittest discover -s tests -v > outputs/round95/tests.log 2>&1
python -m pip wheel . --no-deps --no-build-isolation --no-index -w .cache/round95/package/wheels
python -B -m zipfile -e .cache/round95/package/wheels/metalport-*.whl .cache/round95/unpacked
PYTHONPATH=.cache/round95/unpacked:.cache/wan-mlx:.cache/t2v-env:. python -B -P -c '
import pathlib, metalport, unittest
assert pathlib.Path(metalport.__file__).resolve().parent == pathlib.Path(".cache/round95/unpacked/metalport").resolve()
result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.discover("tests"))
raise SystemExit(not result.wasSuccessful())
' > outputs/round95/wheel-tests.log 2>&1
python -B validation/round95/score.py
```
