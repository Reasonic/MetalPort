# vLLM Metal local engine

[Evidence](../../evidence/round74/results.json) · [Runner](engine.py) · [Installation reference](https://docs.vllm.ai/projects/vllm-metal/en/stable/installation/)

Use the unchanged [round 73](../round73/README.md) runtime in .cache/round74/before/metalport with the same Qwen checkpoint and round 72 regression log. Install the matching release wheels in a separate Apple Silicon Python 3.12 environment. This test used the core wheel's resolved PyTorch 2.14.0 without a nightly override. Dependency resolution needs a network connection. Generation runs offline without a server.

```sh
set -e
mkdir -p .cache/round74 outputs/round74 evidence/round74
(
cd .cache/round74
core=vllm-0.35.0+cpu-cp38-abi3-macosx_11_0_arm64.whl
plugin=vllm_metal-0.35.0-cp312-cp312-macosx_15_0_arm64.whl
curl -fsSL 'https://github.com/vllm-project/vllm/releases/download/v0.35.0/vllm-0.35.0%2Bcpu-cp38-abi3-macosx_11_0_arm64.whl' -o "$core"
curl -fsSL "https://github.com/vllm-project/vllm-metal/releases/download/v0.35.0/$plugin" -o "$plugin"
echo "31e7b8ca7809374be4040c48911f433a8e8a1a27909e7f96231585a0388653c7  $core" | shasum -a 256 -c -
echo "71ae9c25f49e533e223bd4e1a7abababe79c968ec80389b7acd899ea66e352dc  $plugin" | shasum -a 256 -c -
uv venv --python 3.12 env
uv pip install --python env/bin/python "$core" "$plugin"
)
export PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false
export XDG_CACHE_HOME="$PWD/.cache/round74/cache" HF_HOME="$PWD/.cache/round74/hub" VLLM_CACHE_ROOT="$PWD/.cache/round74/cache" VLLM_CONFIG_ROOT="$PWD/.cache/round74/config"
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_METAL_MULTIMODAL_MODE=text-only
for mode in native source dynamic auto defaults precision; do
    .cache/round74/env/bin/python -B validation/round74/engine.py "$mode"
done
python -B validation/round74/score.py
```

All three primary paths specify float32 and vLLM generation settings. The extra native controls vary precision and sampling defaults independently. The runner validates the platform, MLX GPU default, engine configuration, deterministic generation and checkpoint hash. The requested dtype does not certify the precision of every operation in the plugin. The plugin handles computation. No CUDA paged-attention binary is loaded.
