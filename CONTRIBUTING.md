# Contributing to MetalPort

Start with a small failing script and the output of `metalport prepare`. Include your Python, PyTorch and macOS versions, chip, input shapes and dtypes. Remove private paths, secrets, prompts and proprietary source before posting an issue.

For a new operator, describe its input and output contracts, implement an independent numerical reference, and add tests for supported and unsupported cases. Keep dispatch independent of model names and checkpoint paths. Restrict source replacements to reviewed signatures or explicitly recognized extensions. Avoid silent CPU fallback and document precision changes.

Install `python -m pip install -e '.[geometry]'` to run the marching-cubes checks and export meshes. This includes scikit-image and trimesh.

## Run the CPU compatibility tests

From the repository root in a virtual environment, run the following commands.

```sh
python -m pip install -e '.[validation]'
python -m unittest discover -s tests -p 'test_framework.py'
python -m unittest discover -s tests -p 'test_compat.py'
python -m unittest discover -s tests -p 'test_motion.py'
```

For a clean wheel test, install build dependencies and run the packaging checks.

```sh
python -m pip install 'setuptools>=77' wheel
python package_compat.py
python verify_compat_package.py
```

The [pretrained validation guide](REAL_MODELS.md) explains how to reproduce the model checks. Other tests may require Apple GPU access, MLX or the optional dependencies listed in [RUNNERS.md](RUNNERS.md). Include a CPU result and, where available, an MPS result in pull requests. Keep generated outputs and weights out of Git.
