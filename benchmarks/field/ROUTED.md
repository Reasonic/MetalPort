# Dynamic routing and attention on Apple M5

**50/50 selected cases passed on each of two PyTorch builds.** The new kernel computes softmax over the selected scores, reads the matching values and accumulates them in one Metal dispatch. It leaves the selection itself in PyTorch. With four selected tokens per query, for example, there is no need to allocate a separate tensor containing all four value vectors for every query.

[Paired results](../../evidence/field/routed.json) · [Test runner](routed.py) · [Model hashes](routing-lock.json) · [Kernel and graph matcher](../../metalport/compiler/selected_attention.py) · [Guard tests](../../tests/test_routed_attention.py)

## What passed

The baseline was GitHub revision `f228d5c` on PyTorch 2.9.1. Each round covers one failing compatibility check. Related changes share implementations. There were 35 unsupported cases, eight cases missing an index guard and seven cases missing one expected fusion. The seven backbones already executed their internal attention. Their added retrieval step previously stayed in ATen. These targeted tests cannot estimate the percentage of arbitrary CUDA programs that will work.

| Joint U11 and U07 cases | Rounds | Validation |
| --- | ---: | --- |
| Routed matrix products | 10 | Rank 2–6, explicit BMM, windows, blocks, bias, masks and shared query or KV axes |
| Scaled dot-product attention | 8 | Batches, windows, blocks, causal and explicit masks, shared batches and custom scale |
| Score operations | 9 | Leaky ReLU, hard tanh, hard sigmoid, hard swish, log sigmoid, hard and soft shrinkage, approximate GELU and addcmul |
| Selected-value reductions | 8 | Weighted sums in both orders, retained dimensions, row and column products, vector dot, inner reduction and einsum |
| Index safety | 8 | Gather, index selection, take-along-dimension and embedding with slices, views or arithmetic |
| Fresh pretrained checkpoints | 7 | Text and image features with top-four retrieval in the same exported graph |

Each build ran 250 valid replays, 545 fused calls including 75 selected-value calls, and 40 invalid routes. Both builds rejected every invalid route before an indexed read. A test-only dispatch hook stopped the old implementation before an out-of-range MPS read. Valid calls were interleaved with invalid ones. Dynamic graphs check indices at the point of use, including derived indices. Direct top-k selectors can skip a device reduction when their whole source axis fits and no mutation can invalidate the proof.

## Seven new checkpoints

These checkpoints were absent from the previous MetalPort panels. Six use BERT backbones and one uses ViT. Each test loads the pretrained hidden-state encoder with no pooler, then adds the same retrieval operation outside the model. The test uses seeded random token IDs or images and random query vectors. It checks changes in shape, ranking and output values. It does not test language or vision accuracy, and the models do not ship with this retrieval head.

| Checkpoint | Fused sites per graph | Replays across builds |
| --- | ---: | ---: |
| Snowflake/snowflake-arctic-embed-xs | 7 | 10 |
| intfloat/e5-small-v2 | 13 | 10 |
| thenlper/gte-small | 13 | 10 |
| sentence-transformers/paraphrase-MiniLM-L3-v2 | 4 | 10 |
| sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 | 13 | 10 |
| google/bert_uncased_L-2_H-128_A-2 | 3 | 10 |
| WinKawaks/vit-tiny-patch16-224 | 13 | 10 |

**70/70 model replays selected exactly the same token or patch IDs as eager MPS.** Maximum relative L2 error over hidden states and retrieval outputs was 0.000615% or less, against a 0.01% limit. Each graph ran five input batches. Batch sizes ranged from 1 to 3, text lengths from 8 to 128 and query counts from 2 to 32. The final call repeated the first shape with different values and different selections.

The [earlier ten models](DYNAMIC.md) also passed again. All 100 ordinary replays matched eager MPS exactly. The 100 fused replays used 1,560 fused calls with maximum relative error under 0.00236%. These regression checks are separate from the 50 new rounds.

## A scale discrepancy

For the rank-five SDPA test with scale 0.175, PyTorch 2.9.1 eager MPS matched the explicit formula when run alone. After same-shape default-scale calls, eager MPS instead matched 0.25. In the ordered panel its maximum relative error reached 24.08% against a CPU FP64 computation with the requested scale. We kept those eager measurements in the ledger and used the explicit FP64 formula rounded to FP32 as the reference for this case. MetalPort stayed below 0.000011% on both builds. PyTorch 2.14.0 eager MPS also agreed with that reference. This observation is specific to the tested environments and order.

## Limits

The selected-value kernel requires FP32 inference, a last-axis top-k of 1–128 entries, a shared value bank across queries, feature widths through 1,024 and a recognized private reduction. The graph still computes the original scores and top-k. Visible weights, mutation and other unsupported forms prevent this fusion. Where a selector cannot be proved safe, checking live indices may synchronize the device. Dynamic replay still needs named finite shape bounds and exportable code with fixed output structure. Arbitrary fused CUDA kernels and general GPU command capture remain open.

## Matched replay timing

On the M5 with PyTorch 2.9.1, the [timing runner](routed_timing.py) exported the same graph twice, toggling `fuse_attention`. Each graph receives identical precomputed scores and a resident value bank. Timing includes top-k, the weighted value lookup and replay synchronization. It excludes the backbone, query-key product, export, input creation and validation of the results. These numbers apply to this stage only.

| Batch × queries × keys | Selected | Value width | Unfused | Fused | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2 × 16 × 128 | 4 | 384 | 0.499 ms | 0.415 ms | 1.20× |
| 4 × 128 × 512 | 16 | 128 | 1.931 ms | 1.579 ms | 1.22× |
| 4 × 256 × 1,024 | 32 | 128 | 4.759 ms | 3.390 ms | 1.40× |
| 4 × 512 × 1,024 | 64 | 64 | 9.161 ms | 6.459 ms | 1.42× |

Each row uses five warm-up pairs followed by 20 measured pairs in alternating order. Speedup is the ratio of medians. All 100 pairs passed exact index comparison and output checks at 4e-5 relative and 5e-6 absolute tolerance. The ledger includes every measured time.

## Reproduce

Check the recorded results with `python -m benchmarks.field.verify_routed` from the repository root. For GPU tests, use the [dynamic replay environments](DYNAMIC.md#reproduce). The first run below fetches about 862 MiB of configuration and safetensors files. Omit `--fetch` for subsequent runs. The runner verifies file hashes and disables remote model code.

```sh
export PYTORCH_ENABLE_MPS_FALLBACK=0
out=outputs/routed
mkdir -p "$out"
python -m benchmarks.field.routed "$out/primary.json" --fetch
python -m benchmarks.field.routed_timing "$out/timing.json"
python -m unittest discover -s tests -p test_routed_attention.py
```

Use `--only layout sdpa scores sparse guards` for the 43 checks without weights. To rebuild the ledger, run the same panel on PyTorch 2.14.0 with Transformers 5.25.1 as `alternate.json`. Use the same scripts with the package at `f228d5c` on PyTorch 2.9.1 as `baseline.json`. This command intentionally exits with failure after writing results. Set `PYTHONSAFEPATH=1` and prepend the installed package directory to `PYTHONPATH` ahead of the checkout to select the intended runtime.

Run the ten-model command from [the earlier panel](DYNAMIC.md#reproduce) in both new environments, writing `primary-prior.json` and `alternate-prior.json` in the same folder. Combine with `python -m benchmarks.field.verify_routed --combine "$out" --report "$out/local.json"`. The complete unit suite ran 900 tests per installed build with zero failures. The 2.9.1 build skipped one test and 2.14.0 skipped 36.
