# M5 checklist for rounds 204–233

**20 CuPy rounds and 10 CUDA extension rounds passed.** MetalPort ran five SpikingJelly architectures and exercised four DirectVoxGO extensions with the original Python, C++ and CUDA files. The [previous wheel](../../evidence/round204/before.json) at `fc9f03a` stopped at a CuPy import or array creation in the two SpikingJelly groups and a host-side power calculation in DirectVoxGO. Each group stopped on its first failure, so the baseline cannot tell us which individual kernels would have worked in isolation.

## Per-round results

Each row passed in source and dynamic placement from both the checkout and an installed wheel. One replay covers 82 configurations and 189 compiled Metal launches. The maximum absolute error includes intermediate tensors. Live checks use `torch.testing.assert_close` with absolute and relative tolerances of 0.00003 unless exact agreement is required. Implicit MPS fallback was disabled.

| Round | Area | Focus | Configs | Max error | Result |
| ---: | --- | --- | ---: | ---: | --- |
| 204 | U04 | SpikingJelly IF hard reset | 3 | 0 | Pass |
| 205 | U04 | SpikingJelly IF soft reset | 3 | 0 | Pass |
| 206 | U04 | SpikingJelly LIF decay hard reset | 3 | 5.96e-08 | Pass |
| 207 | U04 | SpikingJelly LIF decay soft reset | 3 | 1.19e-07 | Pass |
| 208 | U04 | SpikingJelly LIF additive hard reset | 3 | 0 | Pass |
| 209 | U04 | SpikingJelly LIF additive soft reset | 3 | 0 | Pass |
| 210 | U04 | SpikingJelly ParametricLIF decay hard reset | 3 | 5.96e-08 | Pass |
| 211 | U04 | SpikingJelly ParametricLIF decay soft reset | 3 | 1.19e-07 | Pass |
| 212 | U04 | SpikingJelly QIF hard reset | 3 | 0 | Pass |
| 213 | U04 | SpikingJelly QIF soft reset | 3 | 0 | Pass |
| 214 | U04 | SpikingJelly EIF hard reset | 3 | 1.79e-07 | Pass |
| 215 | U04 | SpikingJelly EIF soft reset | 3 | 1.79e-07 | Pass |
| 216 | U04 | SpikingJelly MNISTNet with QIF | 2 | 1.91e-06 | Pass |
| 217 | U04 | SpikingJelly NMNISTNet with QIF | 2 | 2.09e-06 | Pass |
| 218 | U04 | SpikingJelly CIFAR10Net with QIF | 2 | 2.03e-06 | Pass |
| 219 | U04 | SpikingJelly CIFAR10DVSNet with QIF | 2 | 1.91e-06 | Pass |
| 220 | U04 | SpikingJelly DVSGestureNet with QIF | 2 | 2.5e-06 | Pass |
| 221 | U04 | SpikingJelly MNISTNet with EIF | 2 | 1.79e-06 | Pass |
| 222 | U04 | SpikingJelly CIFAR10Net with EIF | 2 | 2.03e-06 | Pass |
| 223 | U04 | SpikingJelly DVSGestureNet with EIF | 2 | 9.54e-07 | Pass |
| 224 | U03 | DirectVoxGO adam_upd | 3 | 2.38e-07 | Pass |
| 225 | U03 | DirectVoxGO masked_adam_upd | 3 | 1.64e-07 | Pass |
| 226 | U03 | DirectVoxGO adam_upd_with_perlr | 3 | 2.38e-07 | Pass |
| 227 | U03 | DirectVoxGO dense total variation | 3 | 2.38e-07 | Pass |
| 228 | U03 | DirectVoxGO sparse total variation | 3 | 2.38e-07 | Pass |
| 229 | U03 | DirectVoxGO ray distance mask | 3 | 0 | Pass |
| 230 | U03 | DirectVoxGO raw2alpha | 3 | 3.05e-05 | Pass |
| 231 | U03 | DirectVoxGO raw2alpha_nonuni | 3 | 6.1e-05 | Pass |
| 232 | U03 | DirectVoxGO raw2alpha_backward | 3 | 5.96e-08 | Pass |
| 233 | U03 | DirectVoxGO raw2alpha_nonuni_backward | 3 | 1.19e-07 | Pass |

[Full replay](../../evidence/round204/replay.json) · [Inputs and hashes](inputs.json) · [Unit tests](../../evidence/round204/validation.json) · [Compiler suite](../../evidence/round204/compatibility.json)

## U04 · SpikingJelly

[Neuron tests](neurons.py) call the FP32 forward wrappers from [SpikingJelly 0.0.0.0.14](https://pypi.org/project/spikingjelly/0.0.0.0.14/). A separate CPU recurrence checks every time step, including full and partial blocks. All spikes matched exactly. The largest voltage error was 0.00000018.

[Network tests](networks.py) run eight configurations with the upstream CuPy backend against the same networks using their PyTorch CPU backend. Each model runs three frames followed by two more without resetting its state. All **40 of 40 winning classes** agreed per replay. Maximum error was 0.000000060 for votes and 0.00000251 for intermediate membrane voltages. These are full inference passes with four channels, synthetic inputs and seeded weights. Randomized biases ensure the output votes vary. This checks execution and state propagation. It does not measure pretrained accuracy.

MetalPort recognizes guarded CuPy imports and typed argument packers, keeps tensor owners alive and checks a scalar count before narrowing it for a read-only 32-bit reference. A selected pointer can feed a direct load from either of two checked buffers. Stores and derived addresses through ambiguous pointers remain rejected. The compiler preserves precise math when the single `-use_fast_math` hint is present. Arbitrary driver addresses, foreign stream handles and NVIDIA execution parity remain open.

## U03 · DirectVoxGO

[Operator tests](voxels.py) import [DirectVoxGO](https://github.com/sunset1995/DirectVoxGO/tree/341e1fc4e96efff146d42cd6f31b8199a3e536f7/lib) through the project's own JIT loaders. They compare against independent CPU calculations.

- Four updates per shape check the parameters, both moments and the unchanged gradients of ordinary, masked and per-voxel Adam.
- Total variation covers dense updates and zero-gradient masking. The upstream kernel uses the Z weight on both outer axes. The tests use equal X and Z weights. They do not validate independent X weighting.
- Cumulative ray masks matched exactly. The largest discrepancy in the density tests was 0.0000611 on an exponential intermediate, within the relative tolerance. Opacity and explicit backward results were within 0.00000012.

These are extension calls in inference mode. Full scene rendering, autograd training and every other export in the rendering library remain unverified. In a separate [controlled class test](../../tests/test_round204.py), a method replaces tensor and scalar fields together. Invalid updates leave the previous fields intact. Arbitrary mutation, ownership of native resources, generated builds and foreign libraries remain open. The [rectangular Swin merge discrepancy](../round174/README.md#swin-window-merge) remains open.

## Regression checks

The [preceding 30 rounds](../../evidence/round204/previous.json) also ran on the new wheel in both modes. This includes two native queue checks on PyTorch 2.14.0. The same two rectangular Swin inputs disagreed with the mathematical reference. All other recorded comparisons passed.

The [seed ledger](../../evidence/round204/rounds.json) tracks the compiler revisions under development. Each of the 30 rounds reran the fixed 400 programs with a distinct seed, for 12,000 executions. The final checkout and wheel both reran seed 233033. [Qwen](../../evidence/round204/generate.json) matched the preceding run on all 32 generated tokens and the logits hash with both KV reservation and packed linear layers. The [FastWan render](../../evidence/round204/m5.md) took 97.51 seconds, up from 93.43 seconds in the preceding run. Its MP4 hash was unchanged. One timing per build cannot establish a performance trend.

## Reproduction

Run `python -m validation.round204.verify` from the repository root for the offline audit with the standard library. For live tests use an MPS Mac with a CUDA-capable Clang frontend. The [fetcher](fetch.py) verifies 13 pinned DirectVoxGO sources and a SpikingJelly wheel. Review the upstream code before running it.

```sh
python -m pip install 'torch==2.9.1' '.[compiler,cuda-source]' einops
python -m validation.round204.fetch
export PYTHONPATH="$PWD" PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1
python -m validation.round204.run outputs/replay204
python -m unittest discover -s tests
python benchmarks/compatibility/run.py outputs/replay204/compatibility.json --seed 233033
```

For a wheel replay prepend its installation directory to `PYTHONPATH`, use `python -P -m` and check the path in `runtime.log`. The seed sweep uses the round number multiplied by 1,000 plus 33.
