# Extended compatibility results on Apple M5

The [checklist](../../CHECKLIST.md#partial-items) now includes partial native graph replay. **22 of 33** scoped milestones remain verified. Eight have working subsets and three still require an external runtime, reference or device. These are correctness tests on a single M5 with 32 GiB and macOS 26.6.2. They provide no estimate of compatibility across arbitrary projects or inference throughput.

The latest [source and installed package](../../evidence/field/installed.json) passed 826 tests each. Both builds also passed 400 fixed compiler cases across U01, U02, U03, U04 and U07 with seed 699156. Implicit MPS fallback was disabled. Different development builds ran the longer panels. The reports identify runtime digests, including the earlier wheels used for the reductions and module tests. A launch count includes repeated inputs or seeds for the same program.

## What changed

| Item | Working scope and results | Remaining limit |
| --- | --- | --- |
| U01 · CUDA C++ | Packed integer arithmetic and byte views. The two 200-kernel panels passed 1,450,800 launch checks per API, direct and CuPy. | General device libraries and arbitrary scheduling |
| U02 · Triton | Checked numeric expressions in constexpr defaults and module constants. The pointwise panel passed 256,000 checks after the change. | General Python JIT and arbitrary layouts |
| U03 · Extensions | More host-side view operations, including permute, transpose, narrow, squeeze, unsqueeze and reshape. 257,280 checks passed across 200 wrappers, including a second export. | Other host logic and arbitrary external libraries |
| U04 · CuPy | Multi-entry text PTX and packed integer kernels. Both 200-kernel field panels passed through the CuPy adapter. | On the separate [original source panel](../cupy/RESTORED.md), 199/200 built with caller inputs. Case 5 lacks device code. Case 104 built but its two invalid writes were safely rejected. Neither source repair counts. |
| U07 · Attention | Additional forward and first-derivative operations. See [gradient tests](#attention) below. | Other score programs, higher derivatives and exact eager FP32 boundary behavior |
| U11 · Graphs | [Fixed-shape native replay](REPLAY.md), changing inputs and state. [Qwen decode tests](REPLAY.md#token-generation-with-decode-layer-replay) matched all 12,288 token choices. Opt in explicitly. | Full decoder capture, RNG, streams, graph pools and unrestricted operations |
| P15 · DeepSeek-V3 | All 2,960 reduced-model batches matched generated tokens. Five failed the logit tolerance. | Full pretrained generation and numerical differences at routing boundaries |
| U16 · Sharding | MIN, MAX, uneven all-gather and list reduce-scatter passed on two and four local ranks. | Independent accelerators and cross-device recovery |

[Compiler measurements](../../evidence/field/extended-compiler.json) include the random seeds. The [reduction runs](../../evidence/field/installed.json) passed 138,520 checks across 200 persistent programs at seven launch settings, 57 reserve reductions and 67 loops at four tile sizes. These are 324 programs. An additional smoke test used the pinned Triton worker on the [constexpr fixture](../../tests/test_jit_constants.py) with three tile sizes and six lengths.

## Packed arithmetic and assembly

Four [generated CUDA fixtures](packed_dot.py) cover signed and unsigned scalar and four-byte vector operands. We ran them through both the source path and offline NVRTC-generated PTX. All **36,357,632 integer outputs** matched a CPU calculation that explicitly expands bytes, widens arithmetic and checks the final 32-bit result. [Unit tests](../../tests/test_byte_dot.py) cover byte permutation and mixed signedness. Instruction behavior follows the [CUDA integer intrinsics](https://docs.nvidia.com/cuda/cuda-math-api/cuda_math_api/group__CUDA__MATH__INTRINSIC__INT.html) and [PTX instruction reference](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html).

All 400 standalone assembly entries passed 412,672 numerical launches. In a separate run, we packed 389 of the entries under common headers and left 11 separate. The resulting 22 modules passed 206,336 launches. The two runs used different seeds.

On the final wheel we repeated both modes with the **same** 256 seeds and a maximum of 64 entries per bundle. Both passed 103,168 launches and rejected 929 invalid writes. Every kernel had the same maximum error and guard results. [Loader limits](PTX.md#what-changed) still apply. NVRTC ran offline. No NVIDIA GPU executed these tests.

## Attention

[Activation tests](gradients.py) cover SiLU, Mish, softplus, log-sigmoid, log1p of a square and minimum and maximum with ties. A one-channel view exposed a stride error. The fix preserves the intended indexing when that dimension is a singleton.

All 37,240 initial checks passed, including 5,121 decode cases with 32,767 key positions. An [additional 39,958 wide cases](../../evidence/field/installed.json) passed on distinct seeds. These two groups total **77,198** successful comparisons using the higher precision score calculation. The CPU reference performs the dot product, scaling and bias addition in FP64 and rounds to FP32 before applying the score program. This avoids classifying a rounding difference at a sharp threshold as an error in the derivative. The [previous comparison](README.md#attention) with eager FP32 still has 68 mismatches at boundaries.

On the final wheel, [repeating the same 10,240 wide cases](../../evidence/field/activation-pairs.json) passed 10,240 with higher precision scores and **10,230 with eager FP32**. The ten failures involved gradients. For each one, an independent CPU calculation found one visible score where the two references made different minimum or maximum derivative decisions. Both runs used the same inputs, seed sequence, Metal kernels and error limits. We retained the failures and excluded these repeated inputs from the total above.

## Reduced DeepSeek and local communication

The [rank results](../../evidence/field/local-routing.json) use pinned upstream code with seeded random weights on one M5. Each rank count runs the same prompt seeds for the first two configurations. Batch counts include these repeats. The two largest configurations have 53.8 million parameters.

| Attention and router | Ranks | Batches | Within relative logit error of 0.0001 |
| --- | --- | ---: | ---: |
| Naive and sigmoid | 2 and 4 | 980 | 977 |
| Absorbed and softmax | 2 and 4 | 980 | 978 |
| Absorbed and sigmoid | 4 | 500 | 500 |
| Naive and softmax | 2 | 500 | 500 |

The experimental [compensated RMS calculation](compensated.py) improved two earlier routing examples. Across these 2,960 batches it missed the logit threshold six times, one more than the default. It stays in the benchmark only. Token agreement on this panel does not erase [earlier routing failures](README.md#local-ranks).

The [communication test](exchanges.py) checked 20,801 valid operations and seven invalid calls per rank configuration. Gloo stages through CPU memory. U15 remains blocked because these processes share one physical GPU. U12 has no TensorRT runtime with reference engine outputs here. U17 still needs NVIDIA driver and binary tests.

## Reproduce

To audit the saved totals offline, run `python3 -m benchmarks.field.verify_extended` from the repository root. This checks consistency, including the reported failures, without rerunning any GPU programs.

Complete the [field setup](README.md#reproduce), [PTX setup](PTX.md#reproduce) and local checkpoint setup for [native replay](REPLAY.md) first. Use a fresh output directory and run from the repository root. The longer commands can take hours.

```sh
export PYTORCH_ENABLE_MPS_FALLBACK=0 GLOO_SOCKET_IFNAME=lo0
out=outputs/extended
mkdir -p "$out"
python -m unittest discover -s tests
python -m benchmarks.compatibility.run "$out/compat.json" --seed 699156
python -m benchmarks.field.replay --both --output "$out/replays"
python -m benchmarks.field.stress "$out/direct.jsonl" --both --seed 8071000 --count 3600
python -m benchmarks.field.stress "$out/cupy.jsonl" --both --cupy --seed 8071000 --count 3600
python -m benchmarks.field.interfaces "$out/triton.json" U02 --seed 8599000 --count 1280
python -m benchmarks.field.interfaces "$out/wrappers.json" U03 --extended --rectangular --all-exports --seed 8603000 --count 1280
python -m benchmarks.field.nvrtc "$out/packed-nvrtc.json" --packed-dot --ptx-dir "$out/packed"
python -m benchmarks.field.packed_dot "$out/packed.json" --ptx "$out/packed" --count 512
python -m benchmarks.field.ptx "$out/single.json" --seed 2719300 --count 1024
python -m benchmarks.field.ptx "$out/modules.json" --bundle 48 --seed 7000001 --count 512
for size in 1 64
do
  python -m benchmarks.field.ptx "$out/paired-$size.json" --bundle "$size" --seed 8510009 --count 256
done
python -m benchmarks.field.gradients "$out/basic.jsonl" --activations --precise-scores --seed 8970000 --count 7000
python -m benchmarks.field.gradients "$out/wide.jsonl" --activations --precise-scores --large --wide --seed 9070000 --count 10240
python -m benchmarks.field.gradients "$out/decode.jsonl" --activations --precise-scores --large --decode --seed 9170000 --count 20000
python -m benchmarks.field.gradients "$out/more.jsonl" --activations --precise-scores --large --wide --seed 9870050 --count 39958
python -m benchmarks.field.gradients "$out/eager.jsonl" --activations --large --wide --seed 9070000 --count 10240
python -m benchmarks.field.paired --activations "$out/paired.json" "$out/eager.jsonl" "$out/wide.jsonl"
for ranks in 2 4
do
  mode=source
  if test "$ranks" = 4; then mode=dynamic; fi
  python -m benchmarks.field.exchanges "$out/ex$ranks.json" --world "$ranks" --seed 500300 --count 5200
  python -m benchmarks.field.ranks "$out/naive$ranks" --world "$ranks" --mode "$mode" --seed 547800 --attention naive --router sigmoid --dim 512 --layers 8 --count 490 --collectives 4000
  python -m benchmarks.field.ranks "$out/absorb$ranks" --world "$ranks" --mode "$mode" --seed 550900 --attention absorb --router softmax --dim 512 --layers 8 --count 490 --collectives 4000
done
python -m benchmarks.field.ranks "$out/ref0" --world 4 --seed 587100 --attention absorb --router sigmoid --dim 384 --layers 7 --count 500 --collectives 1000
python -m benchmarks.field.ranks "$out/ref1" --world 2 --mode dynamic --seed 591163 --attention naive --router softmax --dim 512 --layers 6 --count 500 --collectives 1000
```

The eager comparison exits with a nonzero status after writing its ten failures. Keep its trace and run the paired analysis on both files.

To test the compensated variant, repeat the rank runs in a new directory with `--compensated`. Use the [reduction setup](README.md#triton-reductions) to prepare matching exports before applying the block, warp, seed and count settings from the installed package report.
