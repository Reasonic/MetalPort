# Dynamic attention and 64-bit reductions on M5

[Checklist](../../CHECKLIST.md) · [Evidence](../../evidence/field/atomic-replay) · [Offline checks](verify_atomic_replay.py)

The practical changes are bounds checks inside conditional branches and loops, an option to fuse just explicit attention calls, and wider integer operations across CUDA C++, PTX, Triton and machine code. These are local compatibility results from a 32 GiB Apple M5 running macOS 26.6.2. They measure correctness. They give no speed comparison with NVIDIA.

## Choosing an attention mode

`capture_dynamic(..., fuse_attention="sdpa")` fuses explicit scaled dot product attention and leaves hand-written matmul and softmax sequences in their original order. It requires a matching attention call. The default remains off. Use `"auto"` to keep native SDPA while fusing supported pointwise score operations.

The [conditional pooling check](conditional.py) runs seven [pinned pretrained encoders](routing-lock.json), including a vision transformer. A test head uses `torch.cond` to select every key or a changing subset of keys. The head and seeded inputs belong to the test. The backbone weights and forward methods are unchanged. Each mode ran five input shapes and both routes on PyTorch 2.9.1 and 2.14.0, with implicit MPS fallback disabled.

| Mode | Accepted replays within tolerance | Largest absolute error | Bad indices rejected |
| --- | ---: | ---: | ---: |
| Native, fusion off | 140/140 | 0 | 70/70 |
| Automatic | 140/140 | 0 | 70/70 |
| Explicit SDPA only | 140/140 | 2.29 × 10⁻⁵ | 70/70 |
| Full fusion | 135/140 | 1.245 × 10⁻⁴ | 70/70 |

[Per-model results](../../evidence/field/atomic-replay/conditional.json) compare to the same backbone and an independent eager pooling call. Native and automatic runs require exact agreement. The two explicit fusion modes use absolute and relative tolerances of 5 × 10⁻⁵. All five misses occurred on ViT. Keeping fusion confined to the two pooling branches brought ViT within tolerance. The full-fusion control exits unsuccessfully when it records those misses.

A [second input set](../../evidence/field/atomic-replay/boundary.json) used seed 453937, repeated keys and selection lengths of 32, 2, 31, 17 and 16. Out-of-range indices alternated between −1 and the live key count. Native, automatic and explicit SDPA each passed another 140/140 replays. Full fusion passed 133/140, with all seven misses on ViT. Each mode rejected all 70 invalid reads. The maximum error with explicit SDPA was 1.82 × 10⁻⁵ or less.

The [control-flow tests](../../tests/test_graph_control.py) also cover a nested conditional, a later failing loop iteration, a varying embedding vocabulary and rollback of earlier writes in both staged and journaled replay. Guard IDs are distinct across nested graphs. An invalid unused branch operand is safe until the corresponding read is actually taken. Writes to external state from inside a branch remain restricted. A late loop failure after an earlier state update rolled back correctly at lengths 2, 64, 65 and 128 for both staged and journaled writes. The PyTorch exporter must still accept the shape constraints.

## Gaussian peak gradients

The new `compile_attention(score_mod, erf_mode="torch_arm")` option uses the ARM vector FP32 approximation order for the tails of `erf`, including calls in decomposed GELU. The central series and `erfc` are unchanged. A one-bit rounding difference can change how a maximum shares its derivative across tied keys. This option targets that specific CPU reference. It makes no promise of bitwise agreement for arbitrary inputs.

| CPU FP32 panel | Default Metal | ARM mode |
| --- | ---: | ---: |
| Original standard shapes | 2,040/2,048 | 2,048/2,048 |
| Additional mixed shapes | 8,188/8,192 | 8,192/8,192 |
| Second mixed sample | 16,358/16,384 | 16,384/16,384 |
| Separate erf-only sample | 8,166/8,192 | 8,192/8,192 |
| **Paired results** | **34,752/34,816** | **34,816/34,816** |

ARM mode also passed 1,024 large-shape and 1,024 long-decode checks, for **36,864/36,864** across both builds. The [original CPU FP32 record](ATTENTION_REPLAY.md#gaussian-score-functions) is preserved. The [new summaries](../../evidence/field/atomic-replay/gaussian.json) include input digests, raw-log digests, all failed inputs and the reference configuration. An input count includes one execution per build. Both builds use the same seeds.

**Why the default stays precise.** With the Gaussian function evaluated in CPU double precision and rounded back to FP32, the default passed 2,048/2,048 original standard cases. ARM mode passed 2,040/2,048. The tests kept the existing output, auxiliary statistics, gradient and Hessian-vector product checks and tolerances. No model or prompt selects the arithmetic automatically.

## Full-prefix replay and cache drift

[Pythia 410M and DistilGPT2](transfer-lock.json) ran with eight prompts, a prefill and 64 continuation steps, two attention configurations and two PyTorch builds. [Automatic backend](../../evidence/field/atomic-replay/prefix-auto.json) and [eager attention](../../evidence/field/atomic-replay/prefix-eager.json) both ran on PyTorch 2.9.1 with Transformers 4.57.3 and PyTorch 2.14.0 with Transformers 5.25.1.

* All **4,160/4,160** dynamic full-prefix replays exactly matched the complete eager prefix logits. Recomputing the prefix costs more work than reusing the cache.
* Eager incremental decoding picked the same token at all **4,160** positions. Only **29/64** prompt runs kept the maximum relative L2 logit error under 5 × 10⁻⁵. The existing [cached replay tests](ATTENTION_REPLAY.md#why-the-uncached-failures-stay-open) compare replay with eager execution of the same cache layout.
* On the first incremental step, the last input to the first QKV projection was identical in every pair. Projecting one row reproduced the cached value for **64/64** pairs and differed from the full-prefix projection. Padding the same row to the prefix length reproduced that projection exactly. A second control recomputed prior keys and values after appending one causally masked position. Earlier cache entries changed in at least one layer in **24/64** runs.
* Projection shape explains an early difference. The [diagnostic](prefix_drift.py) cannot attribute the final error to that operation alone. Neither projection padding nor prefix recomputation is enabled automatically.

**Extending the same prompts to 96 steps.** On the installed wheel, [automatic SDPA](../../evidence/field/atomic-replay/prefix-96.json) and [eager attention](../../evidence/field/atomic-replay/prefix-96-eager.json) each matched all 3,104 full-prefix outputs exactly. Each cached run made the same token choices as its full-prefix reference. The token digests also agreed between attention backends for all 32 model, prompt and build combinations.

| Cached vs full-prefix FP32 | Automatic SDPA within limit | Eager attention within limit |
| --- | ---: | ---: |
| Pythia 410M | 0/16 | 0/16 |
| DistilGPT2 | 12/16 | 11/16 |
| Both | **12/32** | **11/32** |

Changing the attention backend alone did not resolve the logit drift. The 96-step checks include the original prompts and earlier positions. Treat them as longer runs of the same workload.

## CUDA, PTX and Triton atomics

For independent updates, MetalPort runs a parallel reduction. Bitwise AND, OR and XOR can update the two halves independently when no caller observes an intermediate value. Addition propagates each low-word carry once. Device-side unsigned min and max use Metal's native non-fetching 64-bit operations on this M5. The shared-memory path has separate limits.

A caller that reads the old 64-bit value needs one coherent word. Supported cases run on the existing ordered Metal grid with a 65,536-lane limit, a bounded instruction budget and transactional output commit. This costs parallelism. Unit-increment tickets retain their checked fast path. The ordered Triton path is limited to straight-line, independent lanes without block or warp communication. Arbitrary atomics, conflicting mixed accesses and stronger Triton ordering are outside this scope.

| Test | Result on the two builds |
| --- | --- |
| [Source, shared memory, PTX, CuPy and C++](../../evidence/field/atomic-replay/wide.json) | 9,245,184 updates matched integer references. All 20,480 short sources rejected with output preserved. |
| [45 upstream Triton exports](../../evidence/field/atomic-replay/scatter.json) | 92,160 successful launches, 52,099,894 updates and 13,721,272 returned values checked. All 208,896 invalid launches rolled back and 180 unsupported ordering or scope variants were rejected. |
| [Machine-only CUDA images](../../evidence/field/atomic-replay/images.json) | 143 cubins and the same 143 inside fatbins, with 146,432 successful launches, 20,781,904 updates, 11,190,256 returned values and 17,160 rejected launches. |

The [Triton producer](scatter/atomics.py) exercises integer and FP32 addition, integer bitwise operations, signed 32-bit extrema and 32-bit exchange. Dyadic FP32 inputs keep every reference sum exactly representable. The [runner](scatter_run.py) verifies per-bank ticket sets and reconstructs exchange chains without assuming a parallel lane order. The [C++ wrapper tests](wide_reductions.py) check same-width signed-to-unsigned casts with the tensor owner and dtype retained.

The [binary test](atomic_images.py) assembles 13 PTX programs for each of SM70, 72, 75, 80, 86, 87, 89, 90, 100, 101 and 120. CUDA 12.6 produced the first eight targets and CUDA 12.8 the last three. The loader verifies the packed cubin byte-for-byte and accepts the tested GPU-scope 64-bit encodings with zero displacement. Different targets and containers reuse the same algorithms. No device-side execution on NVIDIA was available.

## Comparison with the starting revision

The [translation probe](atomic_acceptance.py) used identical input files and Python environments on each side. Revision `5606d38` rejected all 45 masked Triton exports and all 143 cubins in this panel. The installed wheel from `dd958bf` accepted all of them on both PyTorch builds. The [paired records](../../evidence/field/atomic-replay/before-after.json) include input hashes and the earlier rejection reasons. These cases were chosen specifically to exercise the missing instructions. The launch tests above establish numerical behavior on the Mac.

For a regression check we used the [previous 400 field kernels](ARCHITECTURES.md) with the same binary file hashes, two new input pairs starting at seed 52340100 and both layouts on all 11 targets. The [installed wheel results](../../evidence/field/atomic-replay/regression.json) cover **22/22** target and build combinations. All 70,928 field launches and 81,664 guard checks passed. The largest absolute error was 2.87 × 10⁻⁶ or less. An additional 4,400 probe launches and 4,400 guard checks passed, and the loader rejected all 2,200 corrupted images. The [per-target logs](../../evidence/field/atomic-replay/regression) contain result summaries and digests, with no CUDA binaries.

## Packaged build

Some development sweeps above ran before the last runtime change. We repeated selected checks on the [same installed wheel](../../evidence/field/atomic-replay/wheel.json) on both builds. Before adding the late-loop regression, each unit suite discovered 1,243 tests in both the source checkout and installed package. PyTorch 2.9.1 skipped one per suite and 2.14.0 skipped 18 per suite. Across the four runs, 4,934 tests passed, 38 skipped and none failed. A focused rerun including the new loop test passed 52/52 tests on each installed build.

The package reproduced the original encoder results, including the five full-fusion misses. All 832 shorter full-prefix outputs matched exactly. We reproduced every one of the 64 FP32 and eight double-reference Gaussian misses, then passed each by selecting the appropriate arithmetic. Another 11,520 valid Triton launches passed and 26,112 invalid launches rolled back. These repeats overlap the development panels.

## Reproduce

Run from the repository root. The offline verifier checks counts, paired input digests, expected negative controls, and coverage on both builds. It does not need model weights.

```bash
python -m benchmarks.field.verify_atomic_replay
```

For live tests, use a Mac with MPS, Clang and the compiler dependencies. Keep assertions enabled. Run each build separately with a new output directory. The examples below use Bash. For the model tests, use the files and directory names from [routing-lock.json](routing-lock.json) under `.cache/routed` and [transfer-lock.json](transfer-lock.json) under `.cache/replay`. The scripts check local hashes before loading.

```bash
export PYTORCH_ENABLE_MPS_FALLBACK=0
out=$(mktemp -d)
python -m benchmarks.field.wide_reductions "$out/wide.json" --repeat 512
python -m benchmarks.field.prefix_drift .cache/replay "$out/auto.json"
python -m benchmarks.field.prefix_drift .cache/replay "$out/eager.json" --impl eager
python -m benchmarks.field.prefix_drift .cache/replay "$out/auto96.json" --steps 96
python -m benchmarks.field.prefix_drift .cache/replay "$out/eager96.json" --steps 96 --impl eager
python -m benchmarks.field.conditional .cache/routed "$out/routes.json"
```

Add `--boundary` to the conditional test for repeated keys and a new seed. Add `--full` with a separate output path to include the ViT negative control. The script writes its report before exiting with a failure if any row misses tolerance.

For a short GPU check, run [the 36 paired controls](atomic_gradient_controls.py) with `python -m benchmarks.field.atomic_gradient_controls` on each reference PyTorch version. The following commands reproduce the Gaussian sampling plan. Each output is a new JSONL file and a metadata sidecar. The default-vs-FP32 and ARM-vs-double controls intentionally include failed cases. They still write the entire requested sample.

```bash
run_scores() {
    local tag=$1 seed=$2 count=$3
    shift 3
    python -m benchmarks.field.gradients "$out/$tag.jsonl" \
        --gaussian --peak --second --precise-scores --seed "$seed" --count "$count" "$@"
}
for mode in torch_arm precise; do
    run_scores "$mode-regular" 28601000 1024 --erf-mode "$mode"
    run_scores "$mode-double" 28601000 1024 --erf-mode "$mode" --precise-gaussian
    run_scores "$mode-fresh" 31804000 4096 --erf-mode "$mode"
    run_scores "$mode-extended" 35102000 8192 --erf-mode "$mode"
    run_scores "$mode-isolated" 41273000 4096 --erf-mode "$mode" --erf-only
done
run_scores arm-large 28702000 512 --erf-mode torch_arm --large
run_scores arm-decode 28803000 512 --erf-mode torch_arm --decode
```

For the Triton panel, copy [the exporter](../../metalport/compiler/triton_export.py), [atomics.py](scatter/atomics.py) and [export.py](scatter/export.py) into one directory in a trusted Triton 3.5.1 Linux environment. Run `python export.py` there. Transfer the resulting JSON files into `$out/scatter` on the Mac.

```bash
python -m benchmarks.field.scatter_run "$out/scatter" "$out/scatter.json" --repeat 1024
python -m benchmarks.field.atomic_images "$out/images" --sources
```

Compile the generated PTX with CUDA tools on Linux. Set `CUDA126` and `CUDA128` to the corresponding toolkit roots. Preserve the directory structure.

```bash
for file in "$out"/images/*/*.ptx; do
    folder=$(dirname "$file")
    arch=$(basename "$folder")
    stem=${file%.ptx}
    tools="$CUDA126/bin"
    if [ "$arch" -ge 100 ]; then tools="$CUDA128/bin"; fi
    "$tools/ptxas" -arch="sm_$arch" -o "$stem.cubin" "$file"
    "$tools/fatbinary" -64 --create="$stem.fatbin" \
        --image="profile=sm_$arch,file=$stem.cubin"
done
```

Copy the completed image tree back to the Mac and run the checks.

```bash
python -m benchmarks.field.atomic_images "$out/images" --repeat 256 --output "$out/images.json"
```

To compare compiler acceptance, run the [standalone probe](atomic_acceptance.py) once per revision in each environment. Set `runtime` to a folder containing the desired `metalport` package, `label` to the revision and build name, and use the same generated files each time.

```bash
PYTHONPATH="$runtime" python -P benchmarks/field/atomic_acceptance.py \
    "$out/scatter" "$out/images" "$out/$label.json"
```

Follow the [machine-code replay instructions](ARCHITECTURES.md#reproduce) with `--pairs 2 --seed 52340100` for the 400-kernel regression. Recount just those archived reports in an environment with the compiler dependencies using the following command.

```bash
python -m benchmarks.field.verify_architectures evidence/field/atomic-replay/regression/*.json.gz
```
