# Returning attention maps and updating caches on M5

**50 previously failing cases passed per build**, including eight new pretrained checkpoints with their own attention outputs. The test used PyTorch 2.9.1 with Transformers 4.57.3 and PyTorch 2.14.0 with Transformers 5.25.1 on the same M5. Each case represents a distinct compatibility check. Related operations share compiler changes. [Inputs](visible.py) · [Checkpoint revisions and file hashes](visible-lock.json) · [Paired ledger](../../evidence/field/visible.json)

## Results

| Area | Cases | What was checked |
| --- | ---: | --- |
| Returned probabilities and scores | 11 | Full maps, logits, head averages, entropy, log weights, prefixes, transposes, mass, two value products, maxima and masking |
| Reductions before softmax | 11 | Centering, standardization, row norms, logsumexp, extrema, variance, mean gates, ranges, nested softmax, log softmax and cumulative sums |
| Sparse attention | 8 | Returned top-five probabilities and IDs with eight different value reductions |
| Mutable cache buffers | 12 | Whole and partial copies, transposed and packed writes, index copy, scatter, addition, scaling, interpolation, reset, selective reset and rolling cache |
| New backbones | 8 | Output hidden states and all requested attention maps across five input changes |

On the starting revision `46aa77e`, all 50 failed on PyTorch 2.9.1. For the state tests the harness uses the new `mutable_inputs` argument when available. On each updated build the panel completed 250 valid replays and 675 fused calls, 575 of which also produced probabilities for another consumer. Across both builds, 120 deliberate out-of-range reads after staged writes failed without changing the caller's cache. All 120 following valid steps succeeded. The test checks cache values exactly and includes writing 24 of 24 slots after first tracing a smaller window.

| New checkpoint | Fused sites | Maps per forward |
| --- | ---: | ---: |
| BART base | 18 | 18 |
| DistilBERT base cased | 6 | 6 |
| ESM-2 8M | 6 | 6 |
| FLAN-T5 small | 24 | 24 |
| CamemBERT base | 12 | 12 |
| DINOv2 with registers base | 12 | 12 |
| Swin tiny | 12 | 4 |
| BGE micro v2 | 3 | 3 |

All 80 model replays passed. The largest relative L2 error across the entire panel was below 0.0016%, against a 0.01% threshold. Swin returns the last attention map of each stage. For the sequence-to-sequence models the test passes a decoder mask and checks separate encoder, decoder and cross-attention maps. Models were exported before their first eager call to avoid specializing warmed Python caches. We used random valid token IDs or 224 × 224 inputs with pretrained weights. ESM-2's unused pooler is outside the measured outputs. These are backbone equivalence tests, with no claim about task accuracy or speed.

## How it works

The compiler retains the faster existing score path when a score expression can be fused and its intermediates are private. For a visible score or a row reduction that must stay in ATen, a [second path](../../metalport/compiler/selected_attention.py) consumes the materialized scores and combines softmax with the value product. It writes probabilities when another consumer needs them. This path accepts FP32, up to 4,096 dense keys or 128 selected keys and value widths up to 1,024. It still needs memory for the scores and any returned map.

For [dynamic replay](../../metalport/graph_dynamic.py), writes remain disabled by default. A caller can designate disjoint state tensors by zero-based argument position.

```python
with torch.inference_mode():
    graph = capture_dynamic(
        model.eval(), (queries, cache, update), shapes,
        fuse_attention=True, mutable_inputs=(1,),
    )
    result = graph.replay(queries, cache, update)
```

State is cloned per replay. Validated writes reach the original buffers only after the graph executes and synchronizes successfully. Returned views refer to the staged result. The copy cost and memory usage grow with cache size. This mechanism does not provide atomicity against hardware failures during final copies. Parameters, ordinary inputs, overlapping state, arbitrary writes, general GPU command capture and unconstrained training kernels remain outside the supported scope.

## Reproduce

Use the [dynamic test environments](DYNAMIC.md#reproduce) and run from the repository root. Omit `--fetch` after downloading the pinned configuration and safetensors files.

```sh
python -m benchmarks.field.verify_visible
export PYTORCH_ENABLE_MPS_FALLBACK=0
mkdir -p outputs/visible
python -m benchmarks.field.visible outputs/visible/main.json --fetch
python -m unittest discover -s tests -p test_visible.py
```

Use `--only weights sparse reductions state` without `--fetch` for the 42 checks without model weights. To rebuild the ledger, run the panel again using the second build as `alternate.json` and the original package on PyTorch 2.9.1 as `baseline.json`. Use the current test scripts for every run, set `PYTHONSAFEPATH=1` and put the selected installed package ahead of the checkout on `PYTHONPATH`. The baseline exits with failures after writing results. Combine with `python -m benchmarks.field.verify_visible --combine outputs/visible --report outputs/visible/local.json`.
