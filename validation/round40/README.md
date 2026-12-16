# Training transfer

Run the [fixed CUDA caller](backend.py) on a small synthetic warp and linear regression problem. The [training loop](train.py) uses independent CPU controls, a fixed input, two sets of gradients on the warp and two parameter gradients. AdamW updates the linear layer. The second half is repeated from a checkpoint stored in memory. Use the [round 39 snapshot](../../evidence/round39/results.json) under `.cache/round40/before/metalport` for baseline and historical scoring.

```sh
mkdir -p outputs/round40 evidence/round40
export PYTORCH_ENABLE_MPS_FALLBACK=0 PYTHONPATH=.
PYTHONPATH=.cache/round40/before python -B validation/round40/baseline.py before
for mode in source dynamic; do
  python -B validation/round40/train.py "$mode"
done
PYTHONPATH=.cache/wan-mlx:.cache/t2v-env:. python -B -m unittest discover -s tests -v > outputs/round40/tests.log 2>&1
python -B validation/round40/score.py
```

The [report](../../evidence/round40/results.json) gives all losses, synchronized step timings including backward and updates, initial gradient errors, final state errors and exact replay checks. [Tests](../../tests/test_training.py) include one-sided gradients and boundaries. Only first derivatives are supported.
