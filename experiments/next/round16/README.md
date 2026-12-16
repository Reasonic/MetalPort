# Detection, segmentation and shifted-window attention on M5

This local experiment uses the development tree after v0.14. No third-party source, weights, videos or generated media belong in the package. See the [results](../../../PERFORMANCE.md#three-more-vision-projects) and [checksums](lock.json).

## Fixtures

From the repository root, use a cache at `.cache/round16`. The revisions in the lock are the GitHub codeload tarball revisions. Keep the tarball and commit JSON as `<key>.tgz` and `<key>.json`. Extract regular files under `<key>` with the archive prefix removed, using a data-only tar filter. Use these upstream sources and save the associated checkpoint as `<key>.pth`. Verify all hashes before execution.

| Key | Project | Checkpoint |
| --- | --- | --- |
| yolo | [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX/tree/6ddff4824372906469a7fae2dc3206c7aa4bbaee) | [YOLOX-S](https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.pth) |
| sam | [Segment Anything](https://github.com/facebookresearch/segment-anything/tree/dca509fe793f601edb92606367a655c15ac00fdf) | [ViT-B](https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth) |
| swin | [SwinIR](https://github.com/JingyunLiang/SwinIR/tree/6545850fbf8df298df73d81f3e8cba638787c8bd) | [SwinIR-S ×2](https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/002_lightweightSR_DIV2K_s64w8_SwinIR-S_x2.pth) |

Use the same pinned [competitor packages](../round15/README.md#compare-runtimes) and the earlier fixtures for regression. The test machine used Python 3.13.9, PyTorch 2.9.1 and torchvision 0.24.1. Install pycocotools 2.0.11, loguru 0.7.3, thop 0.1.1.post2209072238 and timm 0.9.16 into the cache's isolated deps directory with `--no-deps` and binary wheels. The system Python environment provided OpenCV and NumPy. Use a clean output directory for a new run. Existing statuses are preserved, including failures.

## Protocol

Use YOLOX's supplied dog photo. [video.py](video.py) verifies an FFV1 round trip before the video demo. The image demo blocks on a keyboard event. The one-frame input exercises the built-in video path without changing its pixels. SAM uses the original JPEG with a 4×4 point grid and four prompts per decoder batch. SwinIR runs all five Set5 images. The CPU controls use upstream options or the script's own device selection. The strict CLI suite forces weights-only loads and disables implicit fallback. The competitor defaults pass imports each shim before torch with the fallback variable unset.

The initial CLI pass used the local runtime fingerprint in [the previous comparison](../../../evidence/round15/competitors.json) before the type and input changes. Recreate that pass only with that earlier source. The scorer omits the historical pass on a fresh run. The final SAM command uses the optional exact input conversion. YOLOX and SwinIR use the default precision policy.

```sh
python -B experiments/next/round16/video.py
python -B experiments/next/round16/run.py cpu
python -B experiments/next/round16/run.py other
python -B experiments/next/round16/run.py defaults
python -B experiments/next/round16/run.py final
python -B experiments/next/round16/score.py
python -B experiments/next/round16/resident.py
python -B experiments/next/round16/aggregate.py
python -B experiments/next/round16/factories.py
python -B experiments/next/round16/regress.py
```

The resident harness constructs each network on CPU before activating a runtime. It measures FP32 execution after placement. The source mode calls the same helper as the in-memory transformation at placement sites. The YOLOX head uses its upstream switch to skip grid decoding. SAM times the image encoder alone. SwinIR uses the padded butterfly input. The factory experiment changes the default device only around an already loaded SwinIR forward. Output hashes must match the native control. The regression harness runs the previous thirteen entry points under both modes and checks against stored artifact hashes.
