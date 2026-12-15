# MetalPort 0.13 · Six unchanged upstream demos

These are offline CPU results on the M5 Mac with Python 3.13.9 and PyTorch 2.9.1. The [validation report](evidence/real-cpu/results.json) records the wheel hashes, call counts, static findings and output checks. All six demos loaded pretrained weights. Every upstream Python file matched its pinned SHA-256 after each run.

| Original entry point | MetalPort 0.11 CPU | MetalPort 0.12 CPU |
|---|---|---|
| [PWC-Net](https://github.com/sniklaus/pytorch-pwc/blob/fc2188815595b9fe3db94c7218c6f051eea0b012/run.py) | Missing CuPy | 5 correlation calls, RGB error 8.81 → 4.37 |
| [LiteFlowNet](https://github.com/sniklaus/pytorch-liteflownet/blob/a81ea7b0d23306412b2b96a55ff28dcc1ae076d8/run.py) | Missing CuPy | 5 correlation calls, RGB error 8.80 → 4.06 |
| [UnFlow](https://github.com/sniklaus/pytorch-unflow/blob/65e7840dc6e811764abc60b155c4f1a86d732e52/run.py) | Missing CuPy | 1 dilated correlation call, RGB error 20.81 → 7.73 |
| [SepConv](https://github.com/sniklaus/pytorch-sepconv/blob/3d94cda8d971c28d43225c8383592703f968b27f/run.py) | Missing CuPy | 2 adaptive convolutions, 35.54 dB on Grove2 |
| [HED](https://github.com/sniklaus/pytorch-hed/blob/eea18d23dd1f961d3166b67eac5956157aecff17/run.py) | Passed | Identical 480×320 PNG to 0.11 |
| [nanoGPT](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/sample.py) | PyTorch disabled CUDA autocast | CPU FP16 autocast active. All 100 sampled characters match the project's native CPU path |

## M5 GPU results

The [v0.12 wheel](evidence/performance/v012-mps.json) ran five projects on MPS. UnFlow hit PyTorch 2.9.1's unsupported border padding in `grid_sample`. We reproduced it in the first v0.13 build. The [shared route](metalport/placement.py) now uses [normalized coordinate clamping](metalport/warp.py) for corner-aligned 2D bilinear sampling on MPS. It applies to matching calls in local source files. UnFlow exercised it twice.

The rebuilt wheel passed **6 of 6** with [dynamic placement](evidence/dynamic-mps/results.json) and **6 of 6** with [source placement and tuning](evidence/tuned-mps/results.json). Both runs disabled implicit MPS fallback. Hooks checked the input, weight and output of every observed convolution, transposed convolution, embedding and linear layer. Each process synchronized MPS before exit. This covers model computation at those boundaries. It permits CPU preprocessing, explicit transfers and output encoding.

| Project | Dynamic vs CPU | Tuned source vs CPU |
|---|---:|---:|
| PWC-Net mean endpoint difference, pixels | 0.00000946 | 0.00000945 |
| LiteFlowNet mean endpoint difference, pixels | 0.00000725 | 0.00000720 |
| UnFlow mean endpoint difference, pixels | 0.00009946 | 0.00010824 |
| SepConv changed RGB values out of 921,600 | 7 | 13 |
| HED changed pixels out of 153,600 | 2 | 2 |
| nanoGPT first-step relative logit error vs native FP32 CPU | 0.0344% | 0.0344% |

[Detailed differences](evidence/performance/gpu-accuracy.json) use the saved v0.12 CPU results for vision. Every changed image value differed by one level. Both SepConv outputs reached 35.54 dB against the real middle frame. Both GPU runs generated the same 100 characters and matched the CPU's top token on the shared prefix. MPS sampling produced a different continuation from CPU. The CPU control uses FP32 and a different random number generator. The five outputs produced on v0.12 MPS matched v0.13 dynamic byte for byte.

## What generalized

The [motion operators](metalport/motion.py) implement FP32 inference in ordinary PyTorch. One channel-mean cost volume supports three different correlation geometries, including strided centers and dilated offsets. Tiled separable convolution accepts different horizontal and vertical kernel lengths and limits the size of broadcast products. Independent tests compare these operators with explicitly unfolded neighborhoods and full two-dimensional filter weights.

The [extension registry](metalport/extensions.py) recognizes four reviewed CuPy implementations by token fingerprint. The runner imports their public inference functions from MetalPort in memory. No model filename, repository name, checkpoint, input, or resolution selects an adapter. Copies with changed Python comments or whitespace can still match. New kernel implementations require review and registration. MetalPort does not translate arbitrary CUDA code. Calls outside the supported dtype, device and shape contracts fail.

The runner also handles Torch Hub checkpoint placement, CUDA seeding and autocast scopes. CPU and MPS have different random number generators and precision behavior. Exact text agreement on this one CPU continuation is a regression check only.

## How to interpret the checks

- The four CuPy demos use pinned January 2025 revisions because those versions require the CUDA kernels under test. All five vision projects come from one maintainer. HED hard-codes CUDA placement. nanoGPT defaults to CUDA and also has an explicit CPU option. It uses the [community Tiny Shakespeare checkpoint](https://huggingface.co/kenpusney/nanoGPT-shakespeare-char-2502/tree/ff8af9de6d66202bae9ea77b6018cd8515cb8c49) and the original vocabulary preparation script.
- PWC-Net and LiteFlowNet used the same 1024×436 image pair. UnFlow used its 1280×384 pair. The RGB metric is mean absolute difference in 8-bit values, before and after bilinear warping, using the same valid pixels within each pair. Coverage was 98%, 98% and 83% respectively. This measures alignment on one pair per model. It does not measure ground-truth flow accuracy.
- SepConv interpolated two 640×480 frames. Its output measured 35.54 dB RGB PSNR against the provided Middlebury Grove2 middle frame. Averaging the two input frames scored 23.28 dB.
- Static review still flags package-relative imports with fallback logic in the flow demos and native CUDA capability probes in nanoGPT. The exercised branches succeeded. No comparison to an NVIDIA backend or MPS speed claim is implied.

## Replay

Review [the manifest](real.lock.json) and the upstream scripts first. They run with normal Python permissions. The validation script stages only the pinned files in a new temporary directory, forces weights-only Torch loading, and starts a new interpreter per demo with the wheel extracted outside the checkout. It uses the demo's working directory and ordinary command-line arguments. It creates a fresh results directory and stores per-model reports after each success.

From the extracted source kit with the wheel in the current directory, use Python 3.11 or newer.

```sh
python -m pip install '.[validation]'
python validate_real.py --fetch --device cpu --wheel metalport-0.13.0-py3-none-any.whl --out replay-cpu
python validate_real.py --device mps --wheel metalport-0.13.0-py3-none-any.whl --out replay-mps
python validate_real.py --device mps --placement source --tune-metal --wheel metalport-0.13.0-py3-none-any.whl --out replay-tuned
python compare_real.py replay-cpu replay-mps
python compare_real.py replay-cpu replay-tuned
```

The initial download is about 807 MB. Omit `--fetch` to require the local cache. Add `--previous path/to/metalport-0.11.0-py3-none-any.whl` to include the CPU controls. Select a subset with `--models pwc sepconv`. The staging step verifies the whole manifest even for a subset. On an idle Mac, use `--device mps` and a different output directory for the Metal pass. The runner disables implicit PyTorch MPS fallback. A script can still explicitly move tensors to CPU for output.

Pretrained weights, third-party sources, test images and generated media are excluded from the source kit.
