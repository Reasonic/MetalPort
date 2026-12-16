# Attention and multi-output kernels

These are local inference probes for [P01 through P04](../../CHECKLIST.md). [Results](../../evidence/round22/results.json) include model hashes, timings and source hashes. [Earlier regression hashes](../../evidence/round22/regression.json) are separate. See the [performance report](../../PERFORMANCE.md#attention-and-multi-output-kernels) for limits.

## Inputs and controls

Use an MPS-enabled Python environment with Torch 2.9.1 and Transformers 4.57.3. Run from the project root. The checkpoint directories under `.cache/ports` are `qwen` for Qwen/Qwen2.5-0.5B-Instruct and `minilm` for sentence-transformers/all-MiniLM-L6-v2. Check the configuration and safetensors SHA-256 values against the report. The operator inputs are the [pinned Unsloth sources](../round20/lock.json) in `.cache/round20`. The harness copies only the imports and the two decorated definitions unchanged. Put a copy of the [previous runtime](../../evidence/round21/results.json) at `.cache/round22/before/metalport` for the negative control. No downloads occur in the probes.

The inference contracts follow the [FlashAttention 2.8.3 interface](https://github.com/Dao-AILab/flash-attention/blob/v2.8.3/flash_attn/flash_attn_interface.py) and [xFormers 0.0.29 bias definitions](https://github.com/facebookresearch/xformers/blob/v0.0.29/xformers/ops/fmha/attn_bias.py). Independent CPU references and rejection cases are in the [FlashAttention](../../tests/test_flash_inference.py), [xFormers](../../tests/test_xops_blocks.py) and [vector](../../tests/test_vector_extended.py) tests.

## Reproduce

Use a fresh evidence directory or archive earlier outputs first. The probes write fixed names. Keep other GPU jobs idle.

```sh
set -e
mkdir -p outputs/round22
export PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1 PYTHONPATH=.
PYTHONPATH=.cache/round22/before python -B -P validation/round22/operators.py before
python -B -P validation/round22/operators.py cpu
for mode in source dynamic
do
  for backend in flash xops
  do
    for model in qwen minilm
    do
      python -B validation/round22/transfer.py "$model" "$mode" "$backend"
    done
  done
  python -B -P validation/round22/operators.py "$mode"
  python -B -P validation/round22/scans.py "$mode"
done
python -B -m unittest discover -s tests -v > outputs/round22/tests.log 2>&1
```

`transfer.py` registers an attention backend for Qwen and intercepts MiniLM SDPA in a test-only TorchFunctionMode. MiniLM measurements include this hook and packing. Seed 108 selects random input token IDs. Neither probe modifies checkpoint code. Both compare one warmup and six alternating synchronized FP32 forwards per path. Model load time is recorded separately. For the paired timings index zero is native PyTorch and index one is MetalPort. `operators.py` resets three buffers before each call, times four calls after warmup and checks all three results against independent CPU formulas. `scans.py` compares a separate centered scan and energy calculation with native MPS and CPU references. Its four errors per case are native scan, native energy, translated scan and translated energy.

## Regression aggregation

`score.py` is a local archive check. It also requires the original cached project fixtures and prior outputs. Recheck all 44 earlier project and placement hashes against [round 21](../../evidence/round21/regression.json). Save the recomputed hashes in `evidence/round22/regression.json`. The older private cache is not distributed. Replay the additional public harnesses with fresh tags on a clean checkout of this revision.

```sh
python -B validation/round19/run.py coverage22:tiny,tiny2,cuda,splat:source,dynamic
python -B validation/round20/run.py coverage22:spy,depth,dino,add_kernel,_fg_kernel,_exact_forward_kernel:source,dynamic
python -B validation/round21/run.py coverage22:style,fixed,softmax,gemm,quant:source,dynamic
python -B validation/round22/optional.py
python -B validation/round22/score.py
```
