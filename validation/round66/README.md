# vLLM cache operators and MPS short-query attention

[Timings and limitations](../../PERFORMANCE.md#paged-cache-and-short-query-attention) · [Evidence](../../evidence/round66/results.json)

Use a preserved round 65 runtime under .cache/round66/before/metalport, [round 59 Qwen inputs](../round59/README.md), [comparison checkouts](../round20/README.md) and the full suite dependencies. The vLLM Python package and compiled extension are absent on this machine. The [extractor](extract.py) verifies a pinned set of files, then copies three complete functions from the original [Python wrappers](https://github.com/vllm-project/vllm/blob/v0.11.0/vllm/_custom_ops.py) into an ignored local module with imports of Torch and Optional. Compare the [cache layout](https://github.com/vllm-project/vllm/blob/v0.11.0/csrc/cache_kernels.cu) and [attention arithmetic](https://github.com/vllm-project/vllm/blob/v0.11.0/csrc/attention/attention_kernels.cuh). No CUDA kernel is executed here.

```sh
set -e
mkdir -p .cache/round66 outputs/round66 evidence/round66
for source_file in vllm/_custom_ops.py csrc/cache_kernels.cu csrc/attention/attention_kernels.cuh; do
curl --proto '=https' -fsSL --retry 2 --max-filesize 750000 "https://raw.githubusercontent.com/vllm-project/vllm/v0.11.0/$source_file" -o ".cache/round66/${source_file##*/}"
done
export PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1
PYTHONPATH=.cache/round66/before python -B validation/round66/before.py before
for mode in mpsify TorchDevice; do
    python -B validation/round66/before.py "$mode"
done
for mode in staged-source staged-dynamic source dynamic; do
    python -B validation/round66/measure.py "$mode"
    python -B validation/round66/generate.py "$mode"
done
for task in long short interleaved; do
    for mode in native source dynamic; do
        python -B "validation/round66/$task.py" "$mode"
    done
done
for mode in native guarded; do
    python -B validation/round66/probe.py "$mode"
done
PYTHONPATH=.cache/wan-mlx:.cache/t2v-env:. python -B -m unittest discover -s tests -v > outputs/round66/tests.log 2>&1
python -B validation/round66/score.py
```

The [operator runner](measure.py) uses paired synchronized trials after a separate first call. Timing pairs list the dense control and then paged attention. Each warm median covers five calls. Writes are verified before the timed section. Staged measurements use the same checked tensor operations with fusion disabled. The [generation test](generate.py) compares native attention and an explicitly substituted last attention module using six warm generations. Both maintain a Transformers cache. Prompt prefill remains native. The adapter also writes the six prefill slots, then appends each new KV and decodes across two pages in reverse physical order.

The [interleaved reproduction](interleaved.py) preserves the allocation sequence of the failing dense control. Each group tests plain, reshaped, explicitly contiguous, masked and promoted FP32 operands. Native failures need not repeat across runs. [Direct upload](probe.py), [grouped heads](long.py) and [device clones](short.py) distinguish other allocation patterns. The clone test uses three ordinary calls, one masked and one promoted. The original failed rank-three control is excluded from reproduction. Tests cover [unbatched promotion and guard exclusions](../../tests/test_sdpa_layout.py) and [cache mutation boundaries](../../tests/test_paged_ops.py).
