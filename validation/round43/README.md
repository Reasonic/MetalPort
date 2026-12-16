# SDXL Turbo on MPS

This measures one 512×512 image from [Stability AI SDXL Turbo](https://huggingface.co/stabilityai/sdxl-turbo/tree/71153311d3dbb46851df1931d3ca6e939de83304). Review the [upstream license](https://huggingface.co/stabilityai/sdxl-turbo/blob/71153311d3dbb46851df1931d3ca6e939de83304/LICENSE.md) before use. Model files and outputs stay in the local cache. Allow about 7 GB for downloaded files. The [fetcher](fetch.py) checks [Git blob IDs and LFS SHA-256 hashes](lock.json) and uses curl with resume support.

Use PyTorch 2.9.1, Transformers 4.57.3 and the [round 20 competitor checkouts](../round20/README.md). The example replay uses an isolated extra import directory for Diffusers 0.35.2 and Accelerate 1.11.0. Dependencies such as safetensors and huggingface_hub must already be present. Use an empty output directory for a fresh run.

```sh
mkdir -p outputs/round43 evidence/round43
python -B validation/round43/fetch.py
python -B validation/round43/run.py cpu matched alternate
python -B validation/round43/score.py
```

[Caller](backend.py) requests CUDA for the original pipeline and the same starting latent in both placements. Native and CPU controls request their own device. [Worker](generate.py) loads the original pipeline on CPU before entering a runtime. This isolates placement and inference from checkpoint loading. Each process runs one instrumented warmup, then three timed resident generations. The CPU reference only runs once. All MPS processes synchronize via the unpatched MPS API. Setup excludes dependency imports, file verification and process creation. Live bytes are a sample after generation.

The initial latent is created on CPU with seed 108 and FP16 storage. No classifier-free guidance or watermark. Models use the same FP16 checkpoint. CPU arithmetic is FP32. MPS uses FP16 with the original pipeline's decoder upcast. Check exact agreement of the final FP32 tensors with native MPS separately from CPU numerical differences. PSNR uses unit signal range and a 160 dB reporting cap. This is a single prompted case on a distilled variant. It cannot establish prompt accuracy, full SDXL support or CUDA equivalence.

The matched case uses a CPU scheduler generator. The alternate case requests an MPS generator for both native MPS and TorchDevice with identical initial noise. This changes the caller and stays separate from the matched comparison. The original TorchDevice error is checked in the local log. Keep logs private.
