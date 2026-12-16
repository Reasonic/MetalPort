# Pretrained Gaussian rendering

Use [Splatter Image](https://github.com/szymanowiczs/splatter-image/tree/78a6ad098e0cdc40c59c8ec98ca4fa439870fabd) and the [Objaverse weights and configuration](https://huggingface.co/szymanowiczs/splatter-image-v1/tree/d71e348f5f65079e3f6d10c6650fcd4fda9f9c9a). Respect upstream research, model and dataset licenses. Only validation code and measurements are included. Place the source tarball under `.cache/splat/source.tgz` with its original top-level directory extracted next to it. Store `model_latest.pth` as `model.pth` and `config_objaverse.yaml` as `config.yaml` there. Check [locked file hashes](render.py) before importing the project. The runner verifies the archive, Python files and included backpack example. The checkpoint loads with weights-only deserialization and inert metadata classes.

Use PyTorch 2.9.1, torchvision 0.24.1, einops, NumPy, PyYAML and Pillow. Keep the [previous package](../../evidence/round41/results.json) in `.cache/round42/before/metalport` and the [two comparison checkouts](../round20/README.md) in their existing locations. The [baseline](baseline.py) imports the renderer in a fresh process. A missing module ends that test. It does not use a MetalPort-assisted competitor.

```sh
mkdir -p outputs/round42 evidence/round42
export PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=0
PYTHONPATH=.cache/round42/before python -B validation/round42/baseline.py before
for mode in mpsify TorchDevice; do
  python -B validation/round42/baseline.py "$mode"
done
for mode in cpu source-a dynamic-a dynamic-b source-b source-c dynamic-c; do
  python -B validation/round42/render.py "$mode"
done
python -B validation/round42/capabilities.py
PYTHONPATH=.cache/wan-mlx:.cache/t2v-env:. python -B -m unittest discover -s tests -v > outputs/round42/tests.log 2>&1
python -B validation/round42/score.py
```

Use a fresh output directory. The CPU controls are saved separately and never included in the public report. Use [operator tests](../../tests/test_raster.py) for an analytic radius, color and rejection cases. See [results](../../evidence/round42/results.json) for numerical checks and stage timings. The separate [device probe](capabilities.py) tests local hardware limits.
