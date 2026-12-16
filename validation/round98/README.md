# Native queues, upstream kernels and routed experts

[Measurements](../../evidence/round98/results.json) · [Summary](../../PERFORMANCE.md#native-queues-and-held-out-kernels)

Use the saved round 97 runtime at .cache/round98/before/metalport, the [checkpoint byte ranges](../round68/README.md), [pinned competitors](../round20/README.md), [isolated runtime](../round74/README.md), Apple command line tools and loopback Gloo. Keep the installed interpreter for the ordinary tests. The input digests are checked before translation. The source and wheel regression suites run in separate processes. Each queue test has a subprocess deadline.

```sh
set -e
mkdir -p outputs/round98 evidence/round98 .cache/round98/vector .cache/round95
export PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1 GLOO_SOCKET_IFNAME=lo0
curl -fLsS https://raw.githubusercontent.com/pytorch/extension-cpp/9f8446e25710c83d85ec26fc55f3ebed2b937767/extension_cpp/extension_cpp/csrc/cuda/muladd.cu -o .cache/round98/muladd.cu
curl -fLsS https://raw.githubusercontent.com/triton-lang/triton/main/python/tutorials/01-vector-add.py -o .cache/round98/add.py
PYTHONPATH=.cache/round98/before python -B validation/round98/before.py
for task in extension bias tune; do
  PYTHONPATH=.cache/round98/before python -B validation/round98/$task.py before
  for mode in source dynamic mpsify TorchDevice; do python -B validation/round98/$task.py "$mode"; done
done
for mode in source dynamic; do
  python -B validation/round98/routed.py "$mode"
  .cache/round74/env/bin/python -B validation/round98/bias.py "isolated-$mode"
  .cache/round74/env/bin/python -B validation/round98/watch.py "$mode"
done
PYTHONPATH=.cache/wan-mlx:.cache/t2v-env:. python -B -m unittest discover -s tests -v > outputs/round98/tests.log 2>&1
python -m pip wheel . --no-deps --no-build-isolation --no-index -w .cache/round98/package/wheels
python -B -m zipfile -e .cache/round98/package/wheels/metalport-*.whl .cache/round98/unpacked
PYTHONPATH=.cache/round98/unpacked:.cache/wan-mlx:.cache/t2v-env:. python -B -P -c '
import pathlib, metalport, unittest
assert pathlib.Path(metalport.__file__).resolve().parent == pathlib.Path(".cache/round98/unpacked/metalport").resolve()
result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.discover("tests"))
raise SystemExit(not result.wasSuccessful())
' > outputs/round98/wheel-tests.log 2>&1
for mode in source dynamic; do
  PYTHONPATH=.cache/round98/unpacked .cache/round74/env/bin/python -B validation/round98/watch.py "wheel-$mode"
done
python -B validation/round98/score.py
```

The upstream CUDA implementation is parsed in full. The CuPy caller is a separate test fixture. The Triton function is extracted with decorators and also exercised with an extra tuning decorator. Neither test establishes package-wide support. The bias reference uses explicit FP64 dense scores. The routing test uses known layer 3 expert IDs from the earlier evidence, checks agreement and temporary file identity on both ranks, and keeps the upstream checkpoints unchanged.
