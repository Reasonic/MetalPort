# Launch-sized shared tiles

[Evidence](../../evidence/round63/results.json) · [Timings](../../PERFORMANCE.md#launch-sized-cuda-shared-memory) · [Negative cases](../../tests/test_dynamic_shared.py)

Use the round 62 runtime at .cache/round63/before/metalport, the [round 46](../round46/README.md) model caches, pinned [competitors](../round20/README.md), pycparser and the suite dependencies. Run in the repository root.

```sh
set -e
mkdir -p .cache/round63 outputs/round63 evidence/round63
export PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1
python -B validation/round63/singleton.py
for task in measure features; do
    PYTHONPATH=.cache/round63/before python -B "validation/round63/$task.py" before
    for mode in source dynamic; do
        python -B "validation/round63/$task.py" "$mode"
    done
done
for mode in mpsify TorchDevice; do
    python -B validation/round63/measure.py "$mode"
done
PYTHONPATH=.cache/wan-mlx:.cache/t2v-env:. python -B -m unittest discover -s tests -v > outputs/round63/tests.log 2>&1
python -B validation/round63/score.py
```

The [fixtures](fixtures.py) use dynamic shared declarations and byte counts with the same numeric operations as earlier static examples. The [runner](measure.py) checks exact binary fractions at the first and last calls against NumPy, including short tiles, offset output guards and changes in block size. Timing arrays give native then translated MPS calls. The first timing is separate. Five synchronized warm samples follow. [Transfer checks](features.py) use eight warm trials with the round 46 inputs and a different sum-of-squares kernel. Reuse of the internal array wrapper does not prove external CUDA pointer interop.
