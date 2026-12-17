# Reusing storage during cached text generation

[Measurements](../../PERFORMANCE.md#reusing-the-key-and-value-cache) · [Model test](decode.py) · [Regression tests](../../tests/test_kv_reserve.py)

## Run the model test

Start in the repository root with a fresh Python 3.13 environment on Apple silicon. Review the terms for [Qwen2.5](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct), [Qwen3](https://huggingface.co/Qwen/Qwen3-0.6B) and [TinyLlama](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0) before fetching the pinned files. You can fetch and run just one model. Use a new output filename for each run.

```sh
set -e
python -m pip install 'torch==2.9.1' 'transformers==4.57.3' 'tokenizers==0.22.1' 'numpy==2.2.6' '.[compiler]'
export PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1
python -m unittest discover -s tests -p test_kv_reserve.py
mkdir -p outputs/cache
python fetch_ports.py qwen qwen3 llama
python validation/round128/decode.py qwen outputs/cache/qwen.json
python validation/round128/decode.py qwen3 outputs/cache/qwen3.json
python validation/round128/decode.py llama outputs/cache/llama.json
```

## What is timed

Each model starts from a native MPS prompt cache in FP32. Each trial copies it and feeds the same initial token. The timer covers eight greedy steps with every layer, the first reservation, subsequent updates and token selection. The device synchronizes before and after the loop. Loading the model, processing the prompt, copying the starting cache and verifying outputs are outside the timer.

The three paths are PyTorch SDPA (`native`), the MetalPort compiler handling a FlashAttention 2 request (`stock`), and the same compiler with `reserve_kv=True` (`reserve`). Two warmups precede six measured rounds, one per ordering of the three paths. The report gives medians and individual samples. Compare paths within a model since prompt lengths and weights vary by model.

Each trial checks all eight predictions and requires finite logits with relative L2 error below 0.0001 against the first native run. Repeated logits must match byte for byte within each path. The two MetalPort paths must also agree byte for byte on logits and on every layer's visible keys and values. The cache hashes are checked on the first and last trial. Counters verify one reservation and seven reuses per layer per trial with the option enabled.

## Build verification

Both the source and installed wheel passed 604 regression tests and [400 compiler cases](../../evidence/round128/compatibility.json) with seed 128126 and implicit MPS fallback disabled. The [community benchmark](../../evidence/round128/m5.md) ran with the default cache setting. Its 81-frame FastWan output matched the [v0.26 video hash](../../evidence/round127/m5.json). FastWan uses a separate MLX implementation.
