# Partial CUDA blocks and vector padding

Start with [the previous runtime](../../evidence/round43/results.json) under `.cache/round44/before/metalport`, [competitor checkouts](../round20/README.md), the [MiniLM cache](../round22/README.md), PyTorch 2.9.1 and the optional CUDA source parser. The [synthetic CUDA fixtures](fixtures.py) test transferred syntax and launch contracts. No CUDA execution is required. [MPS tests](../../tests/test_cuda_guards.py) include offset outputs, canaries and invalid control flow.

```sh
mkdir -p outputs/round44 evidence/round44
export PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1 PYTHONPATH=.
python -B validation/round44/control.py
for task in measure transfer features; do
  PYTHONPATH=.cache/round44/before python -B "validation/round44/$task.py" before
  for mode in dynamic source; do
    python -B "validation/round44/$task.py" "$mode"
  done
done
for runtime in mpsify TorchDevice; do
  python -B validation/round44/measure.py "$runtime"
done
PYTHONPATH=.cache/wan-mlx:.cache/t2v-env:. python -B -m unittest discover -s tests -v > outputs/round44/tests.log 2>&1
python -B validation/round44/score.py
```

The [CUDA harness](measure.py) records prior review findings and loader rejection, then compares NumPy and native MPS against the in-memory translations. Each case has a separate first call and eight synchronized alternating samples per path. The RawKernel output is reused and the inline extension allocates its own destination. First calls can reuse a compiled shader within a process. Competitor checks stop at the missing CuPy import. The inline extension was not compared with competitors.

The [control](control.py) isolates native padding from reversal. The [Triton fixture](transfer.py) compares independent CPU padding, scan, sum and maximum outputs with both placements. The [transfer test](features.py) runs pretrained MiniLM on seeded token IDs and applies a separate masked maximum to the resulting features. The original network is unchanged. The old discrepancy count can vary between runs. Only the corrected paths must match exactly on these tests. See [results](../../evidence/round44/results.json).
