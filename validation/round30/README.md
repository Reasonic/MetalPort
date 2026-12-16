# Eager dispatch, grid gradients and DeepSeek-V3 components

[Results](../../evidence/round30/results.json) · [Interpretation](../../PERFORMANCE.md#routing-and-explicit-gradients)

Use the [round 21](../round21/README.md) pinned upstream inference sources, [round 19](../round19/README.md) interpolation inputs, [round 28](../round28/README.md) Mamba cache and [round 29](../../evidence/round29/results.json) runtime under `.cache/round30/before/metalport`. Download the official [index](https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/e815299b0bcbac849fa540c768ef21845365c9eb/model.safetensors.index.json) and two bounded byte ranges of shard one. The [component test](deep.py) validates hashes, index entries, header offsets, shapes, types and finiteness. The range hashes identify the downloaded bytes. They are not independent verification of the entire shard.

```sh
set -e
mkdir -p .cache/round30 outputs/round30 evidence/round30
base=https://huggingface.co/deepseek-ai/DeepSeek-V3/resolve/e815299b0bcbac849fa540c768ef21845365c9eb
shard=$base/model-00001-of-000163.safetensors
curl -fsSL "$base/model.safetensors.index.json" -o .cache/round30/index.json
curl -fsSL --range 0-1048575 --max-filesize 1048576 "$shard?part=header" -o .cache/round30/header.bin
curl -fsSL --range 3791474383-3795145422 --max-filesize 3671040 "$shard?part=gate3" -o .cache/round30/gate.bin
export PYTORCH_ENABLE_MPS_FALLBACK=0 PYTHONPATH=.
unset METALPORT_STABLE_TOPK
for mode in source dynamic; do
  PYTHONPATH=.cache/round30/before python -B validation/round30/probes.py "$mode" before
  python -B validation/round30/probes.py "$mode" after
done
for mode in cpu source dynamic; do
  python -B validation/round30/deep.py "$mode"
  METALPORT_STABLE_TOPK=1 python -B validation/round30/deep.py "$mode"
done
for mode in cpu source; do
  python -B validation/round30/ties.py "$mode"
done
python -B validation/round19/run.py coverage30:cuda,splat:source,dynamic
python -B validation/round28/run.py coverage30:source:cli coverage30:dynamic:cli
PYTHONPATH=.cache/wan-mlx:.cache/t2v-env:. python -B -m unittest discover -s tests -v > outputs/round30/tests.log 2>&1
python -B validation/round30/score.py
```

The score checks the historical suite size. Use a fresh output tree to retime. The real router uses seeded synthetic features. All weights in the small three-layer model are generated. Only direct `torch.topk` calls are eligible for the opt-in ordering. The tracing step observes native calls and is excluded from timings. Null score entries are masked groups. The upstream expert loop reads counts on the host. General CUDA graph replay, deterministic atomic accumulation and training remain open.
