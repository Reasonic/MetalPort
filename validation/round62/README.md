# Pretrained DeepSeek-V3 block and attention caches

[Evidence](../../evidence/round62/results.json) · [Interpretation](../../PERFORMANCE.md#deepseek-v3-pretrained-transformer-block)

Reuse the [round 61](../round61/README.md) source, router, shared expert and three header caches. Preserve the prior runtime in .cache/round62/before/metalport for the before and score steps. The additional downloads total about 1.1 GiB. Run these commands in the project root.

```sh
set -e
mkdir -p .cache/round62 outputs/round62 evidence/round62
export PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1
unset METALPORT_STABLE_TOPK
base=https://huggingface.co/deepseek-ai/DeepSeek-V3/resolve/e815299b0bcbac849fa540c768ef21845365c9eb
curl --proto '=https' -fsSL --retry 2 --range 0-1048575 --max-filesize 1048576 "$base/model-00004-of-000163.safetensors?part=head62" -o .cache/round62/header4.bin
curl --proto '=https' -fsSL --retry 2 --range 3604319215-3791474382 --max-filesize 187155168 "$base/model-00001-of-000163.safetensors?part=attn3" -o .cache/round62/attn.bin
curl --proto '=https' -fsSL --retry 2 --range 1277554636-1277583307 --max-filesize 28672 https://huggingface.co/deepseek-ai/DeepSeek-V3/resolve/e815299b0bcbac849fa540c768ef21845365c9eb/model-00004-of-000163.safetensors\?part=norm3 -o .cache/round62/norm.bin
python -B validation/round62/fetch.py
PYTHONPATH=.cache/round62/before python -B validation/round62/before.py
for mode in cpu control source dynamic; do
    python -B validation/round62/measure.py "$mode"
done
PYTHONPATH=.cache/wan-mlx:.cache/t2v-env:. python -B -m unittest discover -s tests -v > outputs/round62/tests.log 2>&1
python -B validation/round62/score.py
```

[Data preparation](data.py) checks shard mappings, offsets, shapes, byte counts and SHA-256 of each downloaded range. The [expert manifest](ranges.json) records the ranges selected by the CPU reference using seed 626. It identifies the exact bytes used here without verifying the complete shards. The CPU reference uses the upstream frequency table with explicit real-valued rotary arithmetic, expanded K/V, PyTorch causal attention and host scale expansion. It computes the routing and expert outputs independently of the block forward method.

[Measurement](measure.py) leaves upstream files and weight payloads intact. It allocates one batch and 4,097 positions so the original extended-context scaling stays active. Inactive experts are absent from the template. The test compares prefill, decode, full pass, components and cache contents, including unchanged earlier positions and unused zero storage. Each latency pair lists prefill then decode. The CPU and MPS controls expand scales on the host, while MetalPort source and dynamic load 74 FP8 matrices per layout through the scaled path. The [regressions](../../tests/test_scaled_block.py) cover both supported FP8 formats, missing and malformed declarations and independence of fresh caches.
