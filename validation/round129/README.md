# Exact weight storage during single-token decoding

[Performance and memory](../../PERFORMANCE.md#packed-linear-weights-for-decoding) · [Model script](decode.py) · [Safety tests](../../tests/test_linear_cache.py)

## Reproduce on the tested M5

Use the repository root and Python 3.13 in a fresh environment. Review the checkpoint terms for [Qwen2.5](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct), [Qwen3](https://huggingface.co/Qwen/Qwen3-0.6B), [TinyLlama](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0) and [Gemma 3](https://huggingface.co/unsloth/gemma-3-270m-it) before fetching. You can fetch and run just one model. The scripts verify every pinned file against [ports.lock.json](../../ports.lock.json). Use fresh output names and keep assertions enabled.

```sh
set -e
python -m pip install 'torch==2.9.1' 'transformers==4.57.3' 'tokenizers==0.22.1' 'numpy==2.2.6' '.[compiler]'
export PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1
python -m unittest discover -s tests -p test_linear_cache.py
python fetch_ports.py qwen qwen3 llama gemma
mkdir -p outputs/packed
for model in qwen qwen3 llama gemma
do
  python validation/round129/decode.py "$model" "outputs/packed/$model.json"
done
```

## What the model test compares

The native run uses PyTorch SDPA on MPS. Qwen2.5, Qwen3 and TinyLlama use MetalPort's compiler and cache reservation with packing off (`reserve`) and on (`packed`). Gemma 3 uses sliding windows. Its two MetalPort paths use SDPA without the compiler or cache reservation (`plain` and `packed`). The model code is unchanged. Each row uses the same checkpoint, FP32 activations and identical starting prompt cache across all paths.

The first trial includes initial packing and validation. The paths share a process and run in fixed order on this trial, so first-call times can include different startup costs. Two warmups precede six timed rounds covering every ordering of the three paths. Each trial starts from a new copy of the same native cache and one fixed input token. The timer includes eight full model calls, cache updates and greedy token selection, with MPS synchronization at both ends. Loading, prompt processing and copying the prompt cache are outside the interval. Warm trials reuse packed weights. The reported speedup divides the native median by the packed median.

## Quality checks

- Compare finite logits at all eight steps to native MPS. Require identical top tokens and relative L2 error below 0.0001. Require repeatable hashes per path and identical logits across both MetalPort settings.
- Hash all visible keys and values of every layer after the first and last trials. Both MetalPort settings must agree exactly.
- Run a separate prompt through both MetalPort paths from prefill through 64 greedy predictions. Compare the complete sequence of logits, all selected tokens and the final cache byte for byte. This second prompt is a quality check outside the speed measurement.
- Require actual packed calls and reject a first-use reduction mismatch in the model test. The runtime falls back to PyTorch on that mismatch. [Unit tests](../../tests/test_linear_cache.py) cover edited weights, unsupported layouts, untracked inference tensors, autocast, gradients, memory limits, cleanup and CLI use.

A passing comparison applies to the reported Apple M5, software, inputs and checkpoints. Test the downstream outputs that matter to your application before relying on this experimental route.

## Exercise the CLI with Transformers generation

After fetching Qwen2.5 and installing this checkout, run the [same CUDA script](generate.py) twice. It calls `model.generate()` for 32 greedy tokens. The script prints a hash of all logits and the generated token IDs.

```sh
metalport run --compiler --reserve-kv --report outputs/packed/base.json validation/round129/generate.py > outputs/packed/base.txt
metalport run --compiler --reserve-kv --pack-linear --report outputs/packed/fast.json validation/round129/generate.py > outputs/packed/fast.txt
diff -u outputs/packed/base.txt outputs/packed/fast.txt
```

The [M5 CLI check](../../evidence/round129/generate.json) matched all 32 IDs and the logits hash. Inspect the packed report for `linear/prepared` and `linear/packed`. The source and installed wheel each passed 611 tests and [400 compiler cases](../../evidence/round129/compatibility.json) with implicit CPU fallback disabled and compiler seed 129027. The [community benchmark](../../evidence/round129/m5.md) uses default settings and reproduced the v0.27 FastWan video hash.
