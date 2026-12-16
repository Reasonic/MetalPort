# Bounded expert residency on DeepSeek-V3 and R1

[Measurements](../../PERFORMANCE.md#deepseek-v3-and-r1-expert-residency) · [Evidence](../../evidence/round68/results.json) · [Tests](../../tests/test_expert_bank.py)

Reuse the original source, config and V3 checkpoint slices from [round 62](../round62/README.md). The [R1 reader](r1.py) retrieves about 1.48 GB from the [pinned checkpoint](https://huggingface.co/deepseek-ai/DeepSeek-R1/tree/56d4cbbb4d29f4355bab4b9a39ccb717a14ad5ad) and checks the [range manifest](ranges.json). These hashes cover individual downloads, not entire shards. No remote model code is loaded. The source and index checks require the earlier V3 caches. Preserve the round 67 package under .cache/round68/before/metalport for the before check and scoring. Use the [existing competitor checkouts](../round61/README.md).

```sh
set -e
mkdir -p .cache/round68 outputs/round68 evidence/round68
export PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1
unset METALPORT_STABLE_TOPK
python -B validation/round68/r1.py
PYTHONPATH=.cache/round68/before python -B validation/round68/before.py
for mode in source dynamic; do
    python -B validation/round68/measure.py "$mode"
done
python -B validation/round68/native.py
for mode in mpsify TorchDevice; do
    python -B validation/round68/compare.py "$mode"
done
PYTHONPATH=.cache/wan-mlx:.cache/t2v-env:. python -B -m unittest discover -s tests -v > outputs/round68/tests.log 2>&1
python -m pip wheel . --no-deps --no-build-isolation --no-index -w .cache/round68/package/wheels
python -B -m zipfile -e .cache/round68/package/wheels/metalport-*.whl .cache/round68/unpacked
PYTHONPATH=.cache/round68/unpacked:.cache/wan-mlx:.cache/t2v-env:. python -B -P -c '
import pathlib, metalport, unittest
assert pathlib.Path(metalport.__file__).resolve().parent == pathlib.Path(".cache/round68/unpacked/metalport").resolve()
result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.discover("tests"))
raise SystemExit(not result.wasSuccessful())
' > outputs/round68/wheel-tests.log 2>&1
python -B validation/round68/score.py
```

The original V3 implementation is used with the corresponding R1 checkpoint tensors and matching layer dimensions and routing settings. The reference uses the round 62 expanded CPU attention and residual, then recomputes routing and expert arithmetic with the relevant checkpoint. The three-position block input uses seed 626. The additional one-position R1 MoE uses seed 68. The independent [direct MPS control](native.py) covers only that last case.

The manifest was collected for fixed CPU-selected trajectories. No active list is passed to the demand-loaded block. Every expert index is present in the meta template. Only the post-run eager comparison prunes missing routes. The [measurement](measure.py) checks untouched cache prefixes, exact routing, relative L2 error below 1e-4, bitwise agreement with the eager output, repeated output stability and missing-route rejection. A single machine, file cache state and fixed run order limit timing conclusions.
