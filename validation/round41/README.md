# Short attention and prompted segmentation

Use the [official SAM 2.1 Tiny snapshot](https://huggingface.co/facebook/sam2.1-hiera-tiny/tree/de431c4043854a71d8101e17995dfe596bf101a5) under `.cache/round41/sam/` with the four [locked files](lock.json), the [round 29 dog image](../round29/README.md), [round 22 language models](../round22/README.md), the [competitor checkouts](../round20/README.md) and the [round 40 package](../../evidence/round40/results.json) in `.cache/round41/before/metalport`. Install Accelerate 1.11.0 in the isolated `.cache/round41/extra` path for TorchDevice. Use Transformers 4.57.3. Its image model warns about a video configuration. The harness verifies that all loading discrepancy lists are empty.

```sh
mkdir -p outputs/round41 evidence/round41
export PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1
python -B validation/round41/layout.py
python -B validation/round41/compare.py cpu before corrected eager
python -B validation/round41/language.py qwen
python -B validation/round41/language.py minilm
PYTHONPATH=.cache/wan-mlx:.cache/t2v-env:. python -B -m unittest discover -s tests -v > outputs/round41/tests.log 2>&1
python -B validation/round41/score.py
```

[Runner](compare.py) skips already saved fixed-input trials. Start in an empty output directory to repeat. Each [worker](segment.py) verifies pinned inputs and MPS placement of the tensors, parameters, backbone, decoder and outputs. Preprocess on CPU before importing either competitor. Use the original host transfer method and MPS synchronization. The [placement caller](backend.py) requests CUDA. Model source and weights remain unchanged. The test covers image masks only. No video tracking or CUDA reference. The [layout probes](layout.py) isolate query and cache copies. [Language checks](language.py) cover two other architectures. [Raw results](../../evidence/round41/results.json).
