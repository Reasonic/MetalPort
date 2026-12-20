# Graph capture and mixed-length inference on Apple M5

A batch can now include short and long prompts, pause individual sequences, replace finished prompts and fork a sequence into independent continuations. Each row starts at position zero. The decoder reuses one exported prefill graph and one decode graph **serially across rows**. This keeps the arithmetic comparable to a single unpadded request. It costs one cache per row, and compute time can grow with the number of active rows.

## Try mixed lengths

Use the [SmolLM setup](BF16_REPLAY.md#try-it) with a supported FP32 or BF16 full-attention decoder on MPS, in evaluation mode. Leave autocast off. Here `model` is the loaded causal language model.

```python
import torch
from metalport.graph import capture_decoder

with torch.inference_mode():
    plan = capture_decoder(model, capacity=128, max_batch=4, mixed_lengths=True)
    ids = torch.tensor([[0, 20, 41, 37], [72, 30, 0, 0]], device="mps")
    mask = torch.tensor([[0, 1, 1, 1], [1, 1, 0, 0]])
    scores = plan.prefill(ids, attention_mask=mask)
    assert plan.lengths == (3, 2)

    token = scores.argmax(-1, keepdim=True)
    scores = plan.step(token, active_mask=torch.tensor([True, False]))
    assert plan.lengths == (4, 2)

    scores = plan.select_rows([1, 0, 1])
    assert plan.lengths == (2, 4, 2)
    scores = plan.prefill(ids[:1], mask[:1], replace_rows=[1])
    assert plan.lengths == (2, 3, 2)
```

* `prefill` takes a rectangular int64 MPS tensor. Each mask row must mark one contiguous, nonempty span. Both masks accept boolean or binary uint8, int32 or int64 tensors on CPU or MPS. Padding never enters the embedding lookup. Capacity counts live tokens.
* `step` takes one column of tokens, including a placeholder for each paused row. An inactive row keeps its history, cache and scores, even at capacity. Both calls return logits for the entire batch. Modifying a returned score tensor does not affect later steps.
* `select_rows` accepts indices in the **current** batch. Repeated indices get separate KV storage. `replace_rows` names distinct slots, in the same order as the new prompts. A plain prefill starts over.
* `incremental` and `refreshes` count active row appends over the lifetime of the plan. A refresh rebuilds the prefix at a measured change in GPU arithmetic. Pauses and prefills count toward neither. Changing the model, its weights or numerical settings requires recapture.
* Use the capture thread with exclusive access. Invalid rows abort the operation. Fix the input and retry without advancing the batch. The original [equal-length BF16](BF16_REPLAY.md) and [single-sequence FP32](CAUSAL_REPLAY.md) paths remain the defaults.

## Quality checks

The reference is an independent, unpadded forward for **each** row at its actual length, with the same weights, dtype and attention implementation. Scores use `use_cache=False`. Separate cache checks run the full history with `use_cache=True` and compare every live key and value across all layers. We required finite, exactly equal results. No error tolerance or precision change was used. Each comparison used the same 32 GB M5 and software environment on both sides with implicit MPS fallback disabled. The [initial wheel](../../evidence/field/mixed-replay/package.json) and the [revised wheel](../../evidence/field/mixed-replay/revised.json) differ only in FP32 attention calibration. The runs shared GPU time and do not measure speed.

| Panel | Coverage | Result |
| --- | --- | --- |
| Mixed prompts | 12 checkpoints × 2 builds × 2 precisions | **9,408/9,408** new full-vocabulary score vectors exact. All 3,072 paused rows retained their scores. |
| Fork, replace and retry | 7 checks per session, 26 row results | **1,248/1,248** row results exact, 96 invalid updates rejected with state intact |
| Live cache across both tests | 1,824 row snapshots in 480 batch checks | **1,735,667,712** elements exact |
| Longer independent inputs | 48 runs × 13 snapshots × 4 rows | **2,496/2,496** row results exact, 1,631,704,064 live cache elements exact |
| Original BF16 controls | 12 configurations, 72 trials per mode | **13,968/13,968** exact scores each for [replay and generation](../../evidence/field/mixed-replay/previous.json). The [old fixed cache](../../evidence/field/mixed-replay/baseline.json) missed 304 choices. |

Of 9,216 active appends in the mixed prompt panel, **8,824** used incremental replay and **392** refreshed the prefix. The initial wheel ran the entire panel, boundary checks, BF16 controls, graph tests and queue handoff. After the FP32 correction, we repeated all 24 FP32 mixed prompt and lifecycle cases on the revised wheel. Those 24 results and the original 24 BF16 results make up the table's mixed prompt and lifecycle rows. The longer boundary tests used the initial wheel.

The [mixed panel](../../evidence/field/mixed-replay/mixed.json) uses English, Python, Japanese and Thai prompts from the [earlier BF16 test](BF16_REPLAY.md#additional-inputs). Every fourth turn a given row pauses while the other three advance by greedy selection. Each session has four initial predictions and 192 active appends. Padding and paused cells contain deliberately invalid IDs. The test overwrites caller inputs and outputs after use. It also fills a row to 192 tokens, tries an overflow and a later invalid token, retries, forks a row, diverges the copies, replaces two prompts in reverse slot order and shrinks the batch. These lifecycle checks are counted separately.

The [boundary panel](../../evidence/field/mixed-replay/boundary.json) starts with seeded token histories of lengths 9, 61, 125 and 253. Twelve steps supply new tokens independently of model predictions and pause rows on a different schedule. The final lengths are 19, 71, 135 and 262. Snapshot comparisons include paused rows. Inputs are checked across builds and precisions.

### An FP32 failure the token check missed

On LLM-jp 3 150M (the lock key is `swallow`), PyTorch 2.9.1 made **196/196 correct choices** but only **116/196 score vectors** were identical on the [initial FP32 panel](../../evidence/field/mixed-replay/initial.json). The first drift appeared when one row grew to 37 tokens. Peak relative L2 error was 6.68 × 10⁻⁶. Three of four live caches differed at step 32 and two at step 64.

Synthetic probes of native scaled dot product attention showed that one sample can round identically across a change in how prior positions are computed. The [revised planner](../../metalport/graph_alignment.py) uses the union of refresh points found by three independent probes. It accepts a reduced query tile only where all three probes agree. The two extra probes use private generators independent of the captured projection order. This increases capture work. There is no checkpoint or length exception. The new plan discovered the missing refresh and matched **196/196 scores** and every cache snapshot on unchanged token histories. The [regression test](../../tests/test_graph_calibration.py) simulates disagreements without assuming one GPU's transition lengths.

**Other calibration changes.** Per-head normalization can reduce a four-dimensional tensor. Changing sequence length may change rounding even when the top token stays the same. The FP32 planner now probes that layout in addition to the usual hidden-state layout. It also accounts for multi-query key/value width. Calibration is based on captured operations and device probes. It cannot guarantee exactness on untested weights or systems.

## Guarded callable capture

`metalport.graph.make_graphed_callables(module, sample_args)` exports a fixed-shape inference call. With `--compiler` and `METALPORT_MPS_GRAPH=1` the [script adapter](../../tests/test_graph_callable.py) recognizes `torch.cuda.make_graphed_callables` too. A module keeps its identity and receives a new forward. A plain function returns a callable. Pass positional tensor trees under `torch.no_grad()` or `torch.inference_mode()`, use eval modules and keep bindings, input layout and hooks fixed. Capture before installing top-level hooks. Nested pure output transforms can be exported. Shared allocator pools and autograd are unsupported on this path.

The [backbone results](../../evidence/field/mixed-replay/capture.json) cover **30 exports** on 15 pinned checkpoints across two builds, including BART, FLAN-T5, ESM, Swin, DINOv2 and retrieval models. All **120 calls** matched eager inference across **928 output tensors** (179,631,872 elements). Every changed batch size was rejected. Each export used four distinct inputs and outputs. The test disabled the underlying Python model forward during replay.

## State across graph calls

Use `capture_dynamic` for exported graphs with bounded shapes. A registered buffer can be declared by qualified name and updated in place. This avoids rewriting a module to pass the buffer as a positional argument.

```python
from metalport.graph import capture_dynamic, replay_transaction

class Accumulate(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("total", torch.zeros(8, device="mps"))

    def forward(self, x):
        self.total.add_(x.sum(0))
        return self.total.clone()

with torch.inference_mode():
    x = torch.ones(3, 8, device="mps")
    rows = torch.export.Dim("rows", min=1, max=8)
    state = Accumulate().eval()
    graph = capture_dynamic(state, (x,), ({0: rows},), mutable_buffers=("total",))
    with replay_transaction():
        graph.replay(x)
        graph.replay(x[:1])
    assert torch.equal(state.total, torch.full_like(state.total, 4))
```

Use disjoint, contiguous MPS buffers with stable bindings. The default stages writes. `state_mode="journal"` can back up just the affected locations for supported indexed updates. Later calls in the same transaction see earlier writes. A failed replay aborts the group even if caught inside the block. Discard the outputs on failure. Declared writes, replay counts and private and default MPS generator states are restored. Keep exclusive access on the capture thread and avoid unrelated draws or writes. The scope covers synchronous `DynamicGraph.replay` calls. Arbitrary Python effects, other streams and external device commands are outside it.

The [workflow test](graph_capture.py) feeds real backbone activations to two separate exported stages. One compacts selected rows and writes a table. The other accumulates values and reads selected entries. The tests include empty selections and single rows. **120/120** invalid dependent reads restored both buffers and replay counts. Successful retries matched six tensors per workflow.

## Native queue handoff

For a pure fixed `capture_with_backend("aten", ...)` graph on the [verified native queue build](../../COMPATIBILITY.md#native-queues-and-allocator), call `done = graph.replay_async(stream, wait_for=(ready,))` with recorded producer events. Order consumers with `consumer.wait_event(done)`. Inputs and outputs keep fixed addresses. Before overwriting them, order the next producer after **all** readers. Graphs with host checks, RNG or external writes require synchronous replay. [Explicit MPS generators](../../tests/test_graph_generators.py) are covered separately on that synchronous path.

The [handoff test](../../evidence/field/mixed-replay/handoff.json) runs gate and up projections on two queues, joins them with SiLU, the down projection and a residual, then copies the result on the default queue. It uses first-layer matrices from six checkpoints, two shapes, two precisions and 32 inputs per case. All **768 comparisons** matched eager MPS across 10,895,360 elements with stable addresses. The test forbids explicit global and queue synchronizations during submission. It provides no evidence of hardware overlap or improved latency.

## Scope

U11 remains partial. Guarded PyTorch exports and ordered ATen calls cover specific inference workloads. The [original MPSGraph compiler](TRANSFER.md#numerical-limits) has separate precision limitations. Arbitrary CUDA command capture, unrestricted data-dependent control flow, general asynchronous state and RNG dependencies, arbitrary masks, sliding-window caches and parallel mixed-length execution remain outside these checks.

## Reproduce the checks

From the repository root, use PyTorch 2.9.1 with Transformers 4.57.3 or PyTorch 2.14.0 with Transformers 5.25.1. Use [these download instructions](BF16_REPLAY.md#reproduce-the-checks) for the 12 decoder directories under `weights/` and the earlier BF16 controls. For the backbone tests, download `config.json` and `model.safetensors` from each pinned revision in [visible-lock.json](visible-lock.json) and [routing-lock.json](routing-lock.json) into `weights/visible/<key>` and `weights/routed/<key>` respectively. The runners verify hashes before loading.

```bash
set -eu
export PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1
out=$(mktemp -d)
for name in q3 gpt code bloomz neo small q2 pythia coder swallow smol med; do
  for dtype in bfloat16 float32; do
    python -m benchmarks.field.mixed_replay weights "$name" "$dtype" "$out/$name-$dtype.json"
    python -m benchmarks.field.mixed_replay --boundary weights "$name" "$dtype" "$out/long-$name-$dtype.json"
  done
done
for name in tiny flan esm swin regs bart distil fr; do
  python -m benchmarks.field.graph_capture weights visible "$name" "$out/visible-$name.json"
done
for name in minilm tiny vit arctic gte e5 multilingual; do
  python -m benchmarks.field.graph_capture weights routed "$name" "$out/routed-$name.json"
done
```

On the verified PyTorch 2.14.0 revision only, also run `python -m benchmarks.field.graph_handoff weights "$out/handoff.json"` with the same environment.

To check the archived reports offline with just Python 3.11 or later, run `python -S -m benchmarks.field.verify_mixed_replay`. The verifier checks completeness, report hashes, checkpoint identities, dimensions, histories, exactness and the runtime fingerprint for each panel. It checks internal consistency. Reproducing the numerical comparisons requires the models and GPU.

Both wheel records cover 235 runtime files. On the initial wheel, each suite had 1,274 unit tests. In total, 1,271 passed on 2.9.1 (three queue tests skipped) and 1,256 passed on 2.14.0 (18 skips for dependency or Transformers version requirements). The revised wheel added a calibration regression test. Its suites passed 1,272 and 1,257 tests respectively, with the same skips.
