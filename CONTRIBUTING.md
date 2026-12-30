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

## Run the engine tests

These tests use the CPU. They need the llama.cpp b13044 source, which the [install guide](docs/BETA.md#install) downloads and checks. Without it, many of them are skipped.

```sh
python -m pip install -e . pytest jinja2 'numpy>=1.26'
export MP_TEST_METAL_SRC="$HOME/metalport-build/llama.cpp-b13044/ggml/src/ggml-metal"
export PYTHONPATH="$PWD"
python -m pytest -q tests/test_beta_check.py tests/test_compare_engines.py $(ls tests/test_gguf_*.py | grep -vE 'test_gguf_(blocks|route)\.py')
```

The two files left out use the GPU. GitHub runs these tests and the compatibility tests for every pull request and every push to `main`, see [tests.yml](.github/workflows/tests.yml). It has no GPU tests. If you change a kernel or the engine, also run the [check of a finished build](validation/gguf/README.md#check-a-finished-build) on a Mac and attach its JSON file.

## Check the package

For a clean wheel test, install build dependencies and run the packaging checks.

```sh
python -m pip install 'setuptools>=77' wheel
python package_compat.py
python verify_compat_package.py
```

The [pretrained validation guide](REAL_MODELS.md) explains how to reproduce the model checks. Other tests may require Apple GPU access, MLX or the optional dependencies listed in [RUNNERS.md](RUNNERS.md). Include a CPU result and, where available, an MPS result in pull requests. Keep generated outputs and weights out of Git.
