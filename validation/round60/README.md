# FLUX.2 Klein 4B text-to-image

Use the [pinned public checkpoint](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/tree/e7b7dc27f91deacad38e78976d1f2b499d76a294), PyTorch 2.9.1, Transformers 4.57.3, Accelerate 1.11, huggingface-hub 0.36, safetensors, NumPy, Pillow and the [comparison checkouts](../round20/README.md). Save the round 59 runtime at .cache/round60/before/metalport. This transfer test uses the same runtime hashes and regression log. The additional Diffusers wheel is installed only in a private workspace folder.

```sh
mkdir -p .cache/round60 outputs/round60 evidence/round60
cp outputs/round59/tests.log outputs/round60/tests.log
python -m pip install --no-deps --target .cache/round60/lib --only-binary :all: diffusers==0.37.1
export PYTHONPATH=.:.cache/round60/lib:.cache/t2v-env PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
python -B validation/round60/fetch.py
for mode in native source dynamic mpsify TorchDevice; do
    python -B validation/round60/generate.py "$mode" small > "outputs/round60/small-$mode.log" 2>&1 || exit 1
done
python -B validation/round60/generate.py source sample
python -B validation/round60/score.py
```

The fetcher validates hashes, runs the upstream prompt embedding method through the original Qwen3 encoder on CPU and releases its temporary weights. Keep both text and generation data local. Downloads total about 16 GB. The transformer and VAE occupy 7.92 GB after staging. Each image benchmark uses a fresh process. Keep the regular regression suite on its existing Diffusers version.

The [deployment caller](place60.py) places the transformer, VAE, prompt and starting latent via CUDA requests. Native directly requests MPS. Each run uses the distilled pipeline with four denoising steps, guidance 1 and the same seed. Compare postprocessed tensors before saving the image. Timings exclude file verification, loading, placement, CPU text encoding, final copies and PNG encoding. The first generation is separate from three warmed, synchronized measurements. The larger sample is a single run.
