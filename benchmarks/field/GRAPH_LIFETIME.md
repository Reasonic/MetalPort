# U11.7 on Apple M5 and RTX 4070 Laptop GPU

**All 48 replay snapshots matched on M5 and CUDA.** The [previous test](CLOSE6.md#u117--explicit-replay-passes-cuda-comparison-open) replayed copies, fills and a pure computation. This round adds device conditionals, shared staged state, ordered mutations, reset and recapture. The [stream and allocator comparison](rtx/README.md#graph-lifetime) now includes two CUDA driver versions, a failed unanchored recapture and an independent MPS storage test. See the [plan](../../COMPATIBILITY_PLAN.md) for how local checks are counted.

## What changed

- [Fixed capture](../../metalport/graph_control.py) imports supported torch.cond branches. The [recorder](../../metalport/graph_ops.py) traces both arms once and the [native compiler](../../metalport/graph.mm) builds MPSGraph conditionals. Predicates can change without recapture. Tests exercise nested choices, comparisons, any/all, multiple results and updates after a join.
- [Dynamic replay](../../metalport/graph_dynamic.py) can share an optional [pool](../../metalport/graph.py) across staged writes. It accepts disjoint contiguous byte ranges in one allocation. A returned view takes ownership of its staged allocation. Reuse cannot overwrite it. An exception discards staged slots. Journal mode keeps its stricter storage rules.
- [CommandGraph](../../metalport/graph_commands.py) records device selection and ATen launches with declared external writes. It checks binding and write identities before submission and orders conflicting byte ranges with events.

## Measured results

With implicit MPS fallback disabled, the [layer panel](graph_branches.py) produced **160/160 bitwise matches against independent straight-line MPSGraph captures**. All 160 also passed the existing PyTorch FP32 close check against eager MPS. **96/160 were exact against eager**. These tests measure numerical agreement. They supply no speedup estimate.

| Pinned checkpoint | Tested layer pair | Largest absolute error vs eager on 2.9.1 | On 2.14.0 |
| --- | --- | ---: | ---: |
| DistilBERT base cased | Feed-forward blocks | 0 | 1.91e-6 |
| BGE micro v2 | BERT intermediate layers | 0 | 4.77e-7 |
| CamemBERT base | Intermediate layers | 0 | 4.77e-7 |
| BART base | Encoder first projections | 0 | 0 |
| DINOv2 with registers | Vision MLPs | 0 | 2.63e-6 |

The [checkpoint lock](visible-lock.json) pins revisions and hashes. Eager backbones or encoders produced four activation batches per model from generated inputs. A test router chose between the first two unmodified layers of each kind, 16 replays per checkpoint per build. Python forwards were disabled during replay. This exercises pretrained layers under an added router. It does not establish whole-model conditional capture. BART and DINOv2 were added after the initial three-model panel.

On 2.14.0, exporting both DistilBERT blocks in one torch.cond failed in Dynamo while inspecting the second Python signature. Both builds use separate arm export for this pair. The other four pairs use a single exported torch.cond. In a separate nested square test, 2.9.1 eager MPS power sometimes differed by one BF16 step. Native replay matched the independently computed CPU square rounded to each tested dtype. This does not resolve the [older numerical differences](TRANSFER.md#numerical-limits).

| Test evidence | Passed | Skipped | Failed |
| --- | ---: | ---: | ---: |
| [PyTorch 2.14.0](../../evidence/field/u117/suite-2.14.0.txt) | 86 | 0 | 0 |
| [PyTorch 2.9.1](../../evidence/field/u117/suite-2.9.1.txt) | 76 | 10 native-stream checks | 0 |

The [lifetime regressions](../../tests/test_graph_lifetime.py) include FP32, FP16 and BF16 branches, failed capture cleanup, escaped views, stale bindings, graph and pool release, shared scratch growth from 128 to 4,096 floats, two mutable slices at lengths 2 through 256, recursive leases and transaction rollback. A queue test rejects explicit host waits during submission. Fixed MPSGraph replay itself is synchronous.

The [three-queue run](../../evidence/field/u117/ordered.json) completed 48 events and matched every value against a CPU rule. A device predicate selects a vector, a second queue adds a bias, a copy reads a slice and a fill overwrites a partially overlapping slice. The check includes untouched sentinel elements. After 24 calls the harness resets the graph and plan, reuses the pool and recaptures with a different bias. Both the queue report and the [2.9.1](../../evidence/field/u117/branches-2.9.1.json) and [2.14.0](../../evidence/field/u117/branches-2.14.0.json) model reports reproduced byte for byte in separate processes.

The [RTX 4070 Laptop GPU report](../../evidence/field/u117/ordered-rtx4070.json) reproduced byte for byte in two separate processes on Ubuntu 24.04 under WSL2, Windows driver 576.83 and PyTorch 2.9.1+cu128. All 48 output hashes matched the M5 report on PyTorch 2.14.0. Both runs reported stable tensor addresses, 48 completed events and resets after replays 24 and 48. This checks the three-queue example across different builds. It does not compare speed or run the five-model branch panel on CUDA.

## Try a fixed conditional

```python
import torch
from metalport.graph_control import capture_control

class Route(torch.nn.Module):
    def forward(self, x):
        return torch.cond((x > 0.5).any(), lambda t: t + 2, lambda t: -t, (x,))

with torch.inference_mode():
    x = torch.zeros(8, device="mps")
    graph, out = capture_control(Route().eval(), (x,))
    for value in (0, 1):
        x.fill_(value)
        graph.replay()
        assert torch.equal(out, x + 2 if value else -x)
    graph.reset()
```

Keep all fixed inputs and weights in their original allocations. Read outputs only after replay. Clone them before the next call if you need to retain them. For two separate eval modules use `capture_choice(flag, left, right, (x,))`. Inside a fixed MPSGraph capture use `metalport.graph.cond` with explicit tensor operands. For changing sizes use `capture_dynamic` with bounded dimensions. Pass the same `pool=graph_pool_handle()` object to share staging across serial captures with mutable inputs.

## Reproduce

Run the offline audit at the repository root with Python 3.11 or later. It checks both test logs, checkpoint identities, error summaries and all output fingerprints.

```sh
python -m benchmarks.field.verify_graph_lifetime
```

For each tested Mac environment, use the hashes and versions in the linked reports. Place the pinned config.json and model.safetensors files under .cache/visible/{distil,tiny,fr,bart,regs}.

```sh
export PYTORCH_ENABLE_MPS_FALLBACK=0
export PYTHONPATH=.:tests
python -m benchmarks.field.graph_branches branches.json
python -m unittest -v test_native_graph test_command_graph test_local_runtime \
  test_graph_aten test_graph_dynamic test_graph_async test_graph_rng test_graph_control \
  test_graph_transaction test_graph_program test_graph_callable test_graph_generators \
  test_graph_lifetime test_graph_products test_graph_calibration
```

The [command harness](graph_lifetime.py) requires the verified native queue build on Mac. Run the first command on that build. Run the second on an NVIDIA host with CUDA PyTorch.

```sh
python -m benchmarks.field.graph_lifetime mps ordered.json
python -m benchmarks.field.graph_lifetime cuda cuda.json --compare evidence/field/u117/ordered.json
```

## Remaining limits

The comparator checks output bytes, completed event counts, stable bindings and reset boundaries. The [separate trace harness](rtx/lifetimes.py) records NVIDIA event timestamps and allocator observations across capture, both replay phases, resets and final pool release. MPS staging and CUDA allocator segments have different lifetime rules.

Fixed branches require one Boolean decision and matching fresh tensor results, singly or in a flat tuple. Branch-local mutations, escaping aliases, random draws and host checks are rejected. Keep Python side effects out of capture. Opaque driver calls, arbitrary foreign kernel launches, external stream dependencies, host callbacks, general CUDA allocator capture and rollback of already submitted device work remain outside this implementation.
