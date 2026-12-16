# Long-context Qwen transfer

[Results](../../evidence/round78/results.json) · [Harness](transfer.py)

Use the original [round 75 operator inputs](../round75/README.md), pinned Qwen checkpoint and the round 77 runtime, unpacked package and logs. Save the runtime to .cache/round78/before/metalport. The unchanged runtime reuses the previous regression results.

```sh
set -e
mkdir -p outputs/round78 evidence/round78
export PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1
for mode in source dynamic; do python -B validation/round78/transfer.py "$mode"; done
python -B validation/round78/score.py
```

The harness tokenizes a generated inventory and a question to exactly 509 tokens. It alternates original Transformers attention with an in-memory substitution at every layer. Prefill is native in both paths. The substituted path populates shuffled cache pages and keeps the original Transformers cache for compatibility. The seven subsequent forwards cross from 510 to 516 positions. Each mode checks generated tokens and logits for one initial pair and four warm pairs. The prompt tests numerical agreement only.
