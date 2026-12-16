# LTX-Video pretrained text-to-video

Use the [pinned Diffusers pipeline](https://huggingface.co/Lightricks/LTX-Video/tree/8984fa25007f376c1a299016d0957a37a2f797bb), PyTorch 2.9.1, Diffusers 0.35.2, Transformers 4.57.3, Accelerate 1.11, SentencePiece, NumPy, safetensors and the [comparison checkouts](../round20/README.md). Save the round 56 runtime in .cache/round57/before/metalport. No runtime changes are required for this transfer test.

```sh
mkdir -p .cache/round57 outputs/round57 evidence/round57
cp outputs/round56/tests.log outputs/round57/tests.log
export PYTHONPATH=.cache/round57/before:.:.cache/t2v-env PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
python -B validation/round57/fetch.py
for mode in native source dynamic mpsify TorchDevice; do
    python -B validation/round57/generate.py "$mode" small > "outputs/round57/small-$mode.log" 2>&1 || exit 1
done
python -B validation/round57/generate.py source sample
python -B validation/round57/score.py
```

The fetcher uses curl and checks the [locked file sizes and digests](lock.json). It runs the model's original FP32 T5 encoder on CPU through LTXPipeline's own prompt method. This explicit CPU step happens once before the video trials. The resulting embeddings and masks are saved locally. Temporary encoder files are released before fetching the transformer and VAE. Allow about 28.4 GB of downloads in total and over 30 GiB of free space before starting. The locally retained video weights need about 9.4 GB.

The [CUDA placement caller](place57.py) requests both model components and all three input tensors on CUDA. Native uses explicit MPS. All runs use the same prepacked starting noise, text embeddings, masks and FlowMatch Euler scheduler. The upstream inference pipeline handles guidance, denoising, VAE decode and postprocessing. Report separate load and placement times. First calls and warmed trials synchronize MPS at both boundaries, excluding final host copies and video encoding. Live memory is sampled after a call, not a peak. The small case uses three warmed repetitions. The sample uses separate settings and one call.
