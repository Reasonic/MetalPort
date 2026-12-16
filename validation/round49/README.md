# Liger Kernel row operations

The [runner](measure.py) copies the entire [upstream squared ReLU module](https://github.com/linkedin/Liger-Kernel/blob/b7d2917956cfdd0a5a047c472506cecc9f61b86b/src/liger_kernel/ops/relu_squared.py) byte for byte from a digest-checked archive. To isolate it from unrelated package imports, the temporary package has empty initializers and a utility module with the three original helper definitions for sizing, HIP detection and contiguity. The runner invokes the original forward and backward Python wrappers, including their launch logic, using inference sessions. This establishes operator coverage only. No full Liger installation, optimizer or autograd training pass is involved.

Use Python 3.13 with PyTorch 2.9.1, the [competitor checkouts](../round20/README.md) and a clean output directory. Keep the downloaded archive private.

```sh
mkdir -p .cache/round48 .cache/round49 outputs/round49 evidence/round49
curl -fsSL https://codeload.github.com/linkedin/Liger-Kernel/tar.gz/b7d2917956cfdd0a5a047c472506cecc9f61b86b -o .cache/round48/liger.tar.gz
export PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1
for mode in source dynamic mpsify TorchDevice; do
  python -B validation/round49/measure.py "$mode"
done
PYTHONPATH=.cache/wan-mlx:.cache/t2v-env:. python -B -m unittest discover -s tests -v > outputs/round49/tests.log 2>&1
```

Historical scoring also needs the [round 48 runtime](../../evidence/round48/results.json) under `.cache/round49/before/metalport` and the intermediate PyTorch implementation under `.cache/round49/unfused/metalport`. The scorer checks the prior snapshot, records intermediate hashes and verifies changed modules.

```sh
PYTHONPATH=.cache/round49/before python -B validation/round49/measure.py before
for mode in torch-source torch-dynamic; do
  PYTHONPATH=.cache/round49/unfused python -B validation/round49/measure.py "$mode"
done
python -B validation/round49/score.py
```

Six shapes per dtype include a scalar row, width 31, a three-dimensional input, width 257, width 4,097 and 128 × 8,192. Inputs use seed 143. Compare both the first and final outputs to CPU FP64 rounded to the requested dtype. Native MPS multiplies the positive part by itself, matching upstream arithmetic. An earlier native `square()` control differed by up to 4.77e-7 on the small FP32 case. Use eight alternating synchronized measurements after separate first calls. Intermediate and fused runs use separate processes and can experience different scheduling noise. [Negative tests and independent padded rows](../../tests/test_rows.py) and [measurements](../../evidence/round49/results.json).

The optional wheel check extracts a locally built wheel under `.cache/round49/isolated` and places that directory first on `PYTHONPATH`. Run the suite with Python's `-P` and `-B` flags to avoid shadowing the wheel with the working tree. Confirm the imported path is inside the isolated directory. Store the test log in `outputs/round49/wheel.log` before scoring. The scorer verifies all runtime file hashes and the test count.
