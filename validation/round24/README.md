# Stable softmax

The [four synthetic programs](fixtures.py) exercise direct and multi-block softmax. The planner checks row dataflow, loads, reductions, normalization, predicates and stores. Arithmetic uses resident PyTorch and FP32 accumulation. These tests do not measure CUDA. See [measurements](../../evidence/round24/results.json) and [negative cases](../../tests/test_row_softmax.py).

Use the previous runtime identified by [round 23](../../evidence/round23/results.json) in `.cache/round24/before/metalport` for the rejection baseline. Use a fresh output path when repeating a run. From the repository root with the previous test dependencies available, run

```sh
set -e
export PYTORCH_ENABLE_MPS_FALLBACK=0
mkdir -p outputs/round24 evidence/round24
PYTHONPATH=.cache/round24/before:validation/round24 python -B -P validation/round24/baseline.py
for mode in source dynamic
do
  PYTHONPATH=.:validation/round24 python -B -P validation/round24/measure.py "$mode"
  PYTHONPATH=.:validation/round23 python -B -P -c 'import products,json,sys;print(json.dumps(products.run(sys.argv[1]),allow_nan=False))' "$mode" > "outputs/round24/matrix-$mode.log"
done
python -B validation/round21/run.py coverage24:gemm,softmax:source,dynamic
python -B validation/round20/run.py coverage24:add_kernel,_fg_kernel,_exact_forward_kernel:source,dynamic
python -B -m unittest discover -s tests -v > outputs/round24/tests.log 2>&1
python -B validation/round24/score.py
```

The first entry in timing and error pairs is native MPS, the second is MetalPort. Each comparison includes a separate initial call and six alternating synchronized trials. Input construction, output reset and CPU checks are excluded. Seed 108 controls the data. The FP64 reference is also rounded independently to separate output storage limits from reduction error. A probability sum outside tolerance is accepted only if every element is identical to that rounded reference. Errors remain visible. Temporary score and mask tensors each span at most 1,048,576 elements. This bounds the planned shapes, not Metal driver memory. The source and dynamic runs use the same three dtypes and six shapes.
