# Detection transfer

Use torchvision 0.24.1 and PyTorch 2.9.1. Place the [MMCV 2.2.0 source archive](https://codeload.github.com/open-mmlab/mmcv/tar.gz/refs/tags/v2.2.0), [torchvision checkpoint](https://download.pytorch.org/models/fasterrcnn_mobilenet_v3_large_320_fpn-907ea3f9.pth) and [test image](https://raw.githubusercontent.com/pytorch/vision/v0.24.1/gallery/assets/dog1.jpg) under `.cache/round29` as `mmcv.tgz`, `detector.pth` and `dog.jpg`. The [runner](detect.py) checks the digests and uses the official builder with local weights-only loading. The archived MMCV code was used for interface review. It is not installed or executed.

The [bridge](bridge.py) uses MMCV signatures in place of torchvision pooling and suppression in the validation process only. The model, proposals, transform, head, thresholds, weights and predictor stay unchanged. The test exercises the adapters inside a pretrained detector. It does not count as an unchanged MMCV application. Compare original and mirrored images, one warmup and five synchronized resident forwards each in each process. Startup, weight loading and initial upload are excluded.

```sh
mkdir -p outputs/round29 evidence/round29
export PYTORCH_ENABLE_MPS_FALLBACK=0 PYTHONPATH=.:validation/round29
for spec in :cpu :native :source :dynamic b:dynamic b:source b:native c:source c:native c:dynamic; do
  TRIAL=${spec%:*} python -B -P validation/round29/detect.py "${spec#*:}"
done
PYTHONPATH=.cache/wan-mlx:.cache/t2v-env:. python -B -m unittest discover -s tests -v > outputs/round29/tests.log 2>&1
python -B validation/round29/score.py
```

[Historical scoring](score.py) requires the prior package in `.cache/round29/before/metalport`, its [hashes](../../evidence/round28/results.json) and the recorded suite size. See the [results](../../evidence/round29/results.json) and [operator and negative checks](../../tests/test_regions.py). Two views of the same photo cannot establish COCO accuracy or general speed.
