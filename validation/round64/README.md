# Packed gate and up projections

[Measurements](../../evidence/round64/results.json) · [Interpretation](../../PERFORMANCE.md#packed-triton-projections)

Use the [pinned Liger source and competitor caches](../round50/README.md), [pretrained Qwen checkpoint](../round59/README.md), Transformers and round 63 snapshot in .cache/round64/before/metalport. The [operator runner](measure.py) extracts the original decorated functions and sigmoid helper without edits. For the staged control only, the runner disables the fused emitter for that process. Each timing pair lists native MPS then MetalPort. Warm comparisons reset mutated buffers before timing and use a rounded FP64 reference.

```sh
set -e
mkdir -p .cache/round64 outputs/round64 evidence/round64
export PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1
PYTHONPATH=.cache/round64/before python -B validation/round64/measure.py before
for mode in staged-source staged-dynamic source dynamic mpsify TorchDevice; do
    python -B validation/round64/measure.py "$mode"
done
for mode in source dynamic; do
    python -B validation/round64/generate.py "$mode"
done
PYTHONPATH=.cache/wan-mlx:.cache/t2v-env:. python -B -m unittest discover -s tests -v > outputs/round64/tests.log 2>&1
python -B validation/round64/score.py
```

[Generation](generate.py) additionally extracts the original packed host functions, launch settings and HIP check. It swaps in test modules for the gated projections and keeps both sets of weights resident. The packed weights are a concatenation of the original gate and up tensors. The timing triples list the original pretrained path, combined projections with PyTorch activation, then combined projections with the Liger Metal launch. Each uses the same prompt, cache policy and greedy decoding. Six warm runs rotate the order after the first. This tests a specific application of Liger code, without installing Liger or certifying library-wide compatibility.
