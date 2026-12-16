# Bit-packed FlashInfer attention masks

Use PyTorch 2.9.1, NumPy, the full suite dependencies and the round 55 runtime saved in .cache/round56/before/metalport. Test both placements in separate processes.

```sh
mkdir -p outputs/round56 evidence/round56
export PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1
PYTHONPATH=.cache/round56/before python -B validation/round56/measure.py before
for mode in source dynamic; do
    python -B validation/round56/measure.py "$mode"
done
PYTHONPATH=.cache/wan-mlx:.cache/t2v-env:. python -B -m unittest discover -s tests -v > outputs/round56/tests.log 2>&1
python -B validation/round56/score.py
```

Each case compares bytes with NumPy, attention with the unpacked boolean path and a separate FP64 CPU implementation. The widest case crosses an unaligned tile boundary. The shapes list query then KV length, with eight query heads and two KV heads. Timings are unpacked then packed, one first call then four synchronized trials in alternating order. The packed mask is computed before timing. Byte counts refer to the stored input mask only.
