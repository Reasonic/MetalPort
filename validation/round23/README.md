# Masked matrix products

[Measured results](../../evidence/round23/results.json) · [Scope](../../COMPATIBILITY.md#reviewed-tile-programs) · [Source and launch tests](../../tests/test_matrix.py)

The [three synthetic fixtures](fixtures.py) use masked K loops, explicitly strided matrices and an optional batch. The previous planner rejected all three. These are operator tests using random inputs and selected pretrained weights. They do not execute an upstream Triton installation, CUDA binary or entire model.

Run from the repository root with a fresh output directory, the [round 22 checkpoint cache](../round22/README.md) and its exact previous runtime under `.cache/round23/before/metalport`. The code checks the weight hashes. For the full unit suite, include the same optional dependencies used in the prior rounds.

```sh
set -e
mkdir -p outputs/round23 evidence/round23
export PYTORCH_ENABLE_MPS_FALLBACK=0
PYTHONPATH=.cache/round23/before:validation/round23 python -B -P validation/round23/products.py before
for mode in source dynamic
do
  PYTHONPATH=.:validation/round23 python -B -P validation/round23/products.py "$mode"
done
python -B -m unittest discover -s tests -v > outputs/round23/tests.log 2>&1
python -B validation/round21/run.py coverage23:gemm,softmax:source,dynamic
python -B validation/round20/run.py coverage23:add_kernel,_fg_kernel,_exact_forward_kernel:source,dynamic
python -B validation/round23/score.py
```

`products.py` uses seed 108. Cases include a transposed matrix and column-strided operand, a strided three-way batch, MiniLM layer zero's query weight and Qwen layer zero's gate weight. The latter two share the transposed weight across two batches through a zero input batch stride. Each output is a transposed slice with guard columns. The native and adapted paths write into that same buffer using FP32 accumulation. Native MPS is first in each timing array. Each path has one initial measurement followed by eight alternating, synchronized resident samples. Timings exclude model loading and fixture preparation. Relative L2 uses a CPU FP64 product and activation on the same rounded inputs. It includes output rounding. Earlier projects are represented here by the five affected Triton regressions. See [round 22](../round22/README.md) for the broader regression run before this change.
