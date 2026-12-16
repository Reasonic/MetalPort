# Compact block outputs and video interpolation

The [extension test](measure.py) and [ComfyUI node test](nodes.py) exercise independent routes. The video models do not use the synthetic CUDA reductions.

## Reproduction

Use Python 3.13, PyTorch 2.9.1, torchvision, pycparser, PyYAML, NumPy, Pillow, einops, psutil, the [competitor checkouts](../round20/README.md) and the extras for the full test suite. The [fetcher](fetch.py) checks the [source and weight digests](lock.json) before extracting into the ignored cache. Review upstream licenses before use. The runner rechecks imported source files, demo frames, config and model weights. It runs the two node classes directly with ComfyUI's own device manager. There is no web server, dependency installation or node manager.

```sh
mkdir -p .cache/round47 outputs/round47 evidence/round47
python -B validation/round47/fetch.py
export PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1
for mode in source dynamic; do
  python -B validation/round47/measure.py "$mode"
done
for mode in cpu mapped native source dynamic mpsify TorchDevice; do
  python -B validation/round47/nodes.py "$mode"
done
PYTHONPATH=.cache/wan-mlx:.cache/t2v-env:. python -B -m unittest discover -s tests -v > outputs/round47/tests.log 2>&1
```

Historical comparisons and scoring require the [round 46 runtime](../../evidence/round46/results.json) in `.cache/round47/before/metalport` and the intermediate runtime with grid sampling but without the checkpoint optimization in `.cache/round47/grid/metalport`. Both sets of hashes are recorded. Intermediate behavior can also be tested with round 46's `compat.py` and round 47's other files, although that combination has different hashes.

```sh
for task in measure nodes; do
  PYTHONPATH=.cache/round47/before python -B "validation/round47/$task.py" before
done
for mode in grid-source grid-dynamic; do
  PYTHONPATH=.cache/round47/grid python -B validation/round47/nodes.py "$mode"
done
python -B validation/round47/score.py
```

## Checks and limits

[Three extensions](fixtures.py) allocate a compact output per launch. Loader setup and first calls are separate from eight alternating synchronized samples. Native PyTorch uses concatenation for tails. Compare first and final calls with an independent NumPy FP32 tree. [Invalid bindings](../../tests/test_compact_binding.py) include a mismatched divisor, grid, block, output options and pointer order.

Each node receives the same two upstream photographic frames resized to 256 × 144 and multiplier two. Verify both endpoints and score only the generated frame. The upstream IFRNet caller passes its timestep and scale positionally. Its architecture accepts them in the opposite order. We preserve that behavior and compare the identical invocation across devices. An earlier 192 × 112 trial failed the AMT CPU validity check. Its smallest correlation level has height one and the upstream interpolation formula divides by height minus one. This measurement only covers the larger input.

AMT-S stores tensors on CUDA device zero. The benchmark maps the legacy pickle name `typing.OrderedDict` to the standard `collections.OrderedDict` in a temporary PyTorch context for the verified checkpoint. This affects every backend equally and keeps weights-only deserialization. MetalPort does not install a global checkpoint allowlist. CPU and assisted MPS controls explicitly load to CPU. Assisted MPS also uses contiguous operands and clamps corner-aligned border grids before zero-padded sampling. Native MPS, mpsify, TorchDevice and MetalPort receive no such harness adaptations.

One process per mode. The initial instrumented node call captures the actual model and arguments, excluding imports and image preparation. Five synchronized resident forward calls follow a separate warmup. Three additional complete node calls include checkpoint loading, model construction, device transfers, output assembly and cache handling. Controls include CPU agreement, repeated outputs, parameter and output placement and unchanged input endpoints. Generated images stay in the private cache or ignored outputs. Results do not measure temporal accuracy, CUDA equivalence or complete ComfyUI workflows.

[Grid sampling regression tests](../../tests/test_grid_forward.py) · [Checkpoint regression tests](../../tests/test_load_into.py) · [Measurements](../../evidence/round47/results.json)
