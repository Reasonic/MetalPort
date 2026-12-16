# Block-scaled FP8 shards and a pretrained MoE forward

[Timings](../../PERFORMANCE.md#deepseek-v3-pretrained-expert-routing) · [Evidence](../../evidence/round61/results.json) · [Additional range hashes](ranges.json)

Use the original [round 21 source archive](../round21/README.md), the index, header and router downloads from [round 30](../round30/README.md), and the [round 15 competitor caches](../../evidence/round15/competitors.json). Use PyTorch with MPS and Gloo, safetensors and the prior suite dependencies. The before check and score script require a preserved round 60 copy of the metalport directory under .cache/round61/before. The current measurements can run independently of those two checks.

Run from the project root on an idle Mac. The network steps request bounded byte ranges from the [pinned checkpoint](https://huggingface.co/deepseek-ai/DeepSeek-V3/tree/e815299b0bcbac849fa540c768ef21845365c9eb). The hashes identify the bytes used here. They do not authenticate entire shards. Preparation verifies the index, offsets, shapes, data types and range hashes, then repackages the original tensor data in local safetensors files. Leave these files unchanged between preparation and testing.

```sh
set -e
mkdir -p .cache/round59 .cache/round61 outputs/round61 evidence/round61
base=https://huggingface.co/deepseek-ai/DeepSeek-V3/resolve/e815299b0bcbac849fa540c768ef21845365c9eb
curl --proto '=https' -fsSL --range 3795145423-3883247310 --max-filesize 88101888 \
  "$base/model-00001-of-000163.safetensors?part=experts3" -o .cache/round61/experts.bin
export PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1 GLOO_SOCKET_IFNAME=lo0
unset METALPORT_STABLE_TOPK
python -B validation/round61/ranges.py
PYTHONPATH=.cache/round61/before python -B validation/round61/before.py
for task in measure complete; do
  for mode in source dynamic; do
    python -B "validation/round61/$task.py" "$mode"
  done
done
for mode in mpsify TorchDevice; do
  python -B validation/round61/compare.py "$mode"
done
PYTHONPATH=.cache/wan-mlx:.cache/t2v-env:. python -B -m unittest discover -s tests -v > outputs/round61/tests.log 2>&1
python -B validation/round61/score.py
```

[The branch check](measure.py) covers the shared MLP and expert 0, including a middle slice spanning intermediate features 682 through 1,364. Each decoded slice matches a full CPU decode exactly. A deliberate mismatch in scale names must fail before either rank can proceed. [Unit tests](../../tests/test_fp8_sharding.py) also cover five uneven partitions, two FP8 formats and invalid scale grids.

[The routed forward](complete.py) uses row 8 of the same 256-vector synthetic batch, chosen to include expert 0. The independent CPU formula and both MPS gates must agree on the expected expert IDs before timing. The harness explicitly substitutes partitioned MLPs and schedules the CPU rank in upstream execution order. Inactive experts have no allocated weights. The fixed input limits the downloaded bytes and cannot test arbitrary routing or automatic model conversion. The unpartitioned control uses the original MLPs. Both call the original MoE forward. In the JSON, each pair gives the unpartitioned control first and the two-rank result second. Implicit MPS fallback stays disabled throughout.
