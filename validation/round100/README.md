# Live expert routing and whole-checkpoint stages

[Data](../../evidence/round100/results.json) · [Report](../../PERFORMANCE.md#live-routing-and-checkpoint-partitions) · [Unit tests](../../tests/test_pipeline.py)

Use the round 99 snapshot in .cache/round100/before/metalport, the [DeepSeek layer ranges](../round68/README.md), the [Qwen setup](../round95/README.md), and two local Gloo ranks. The checkpoint loader needs safetensors and the Qwen harness uses Transformers 4.57.3. The temporary expert files are deleted when the processes exit.

```sh
set -e
mkdir -p .cache/round95 outputs/round100 evidence/round100
export PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1 GLOO_SOCKET_IFNAME=lo0
PYTHONPATH=.cache/round100/before python -B validation/round100/before.py
for task in live pipeline disconnect; do
  for mode in source dynamic; do python -B validation/round100/$task.py "$mode"; done
done
PYTHONPATH=.cache/wan-mlx:.cache/t2v-env:. python -B -m unittest discover -s tests -v > outputs/round100/tests.log 2>&1
python -m pip wheel . --no-deps --no-build-isolation --no-index -w .cache/round100/package/wheels
python -B -m zipfile -e .cache/round100/package/wheels/metalport-*.whl .cache/round100/unpacked
PYTHONPATH=.cache/round100/unpacked:.cache/wan-mlx:.cache/t2v-env:. python -B -P -c '
import pathlib, metalport, unittest
assert pathlib.Path(metalport.__file__).resolve().parent == pathlib.Path(".cache/round100/unpacked/metalport").resolve()
result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.discover("tests"))
raise SystemExit(not result.wasSuccessful())
' > outputs/round100/wheel-tests.log 2>&1
python -B validation/round100/score.py
```

The [live test](live.py) builds its expert tables from available checkpoint ranges. These were collected for earlier fixed inputs. The live gate determines the call order. No worker receives the selections in advance. The 23 V3 entries and 29 R1 entries include the shared expert. The test places small forwarding modules in the pretrained upstream block for the split run. It compares a full three-position CPU calculation, local MPS with resident weights and two Gloo ranks using the same prefill and decode. It checks the complete live cache prefix and repeated calls.

The [Qwen test](pipeline.py) splits all 290 entries in one checkpoint into two disjoint groups. It constructs local 12-layer Transformers stacks on meta and supplies only the corresponding local keys. Rank zero owns the tied embedding and output weights. Rank one owns final normalization. All 24 KV caches stay local to their rank. The Gloo group rejects inconsistent partitions, a bad activation shape and reuse after failure. The [disconnect test](disconnect.py) uses a separate short-lived group in each mode. The worker exits the group after receiving the activation shape and before receiving the first result. Rank zero must fail within the timeout allowance and reject further work.
