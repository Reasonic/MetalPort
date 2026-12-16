# Replaying the CUDA extension and quantization tests

Use an idle Apple silicon Mac. The [measurements](../../PERFORMANCE.md#cuda-extensions-and-block-fp8) used Python 3.13.9, torch 2.9.1, torchvision 0.24.1, NumPy, Pillow, tqdm and safetensors. Start with an empty `outputs/round21` directory. The driver resumes by skipping existing status records, including errors. Review the external projects and their licenses before executing them. No library installation, compiler or network access is required during measurement.

## Inputs

Keep the following in `.cache/round21`. Check [lock.json](lock.json) before extraction. For tar archives, use the data-only extraction filter and retain the top-level revision folder. The runner verifies source files against the archives and checks digests before launching.

| Local file | Source |
| --- | --- |
| `stylegan2-pytorch.tgz` | [rosinality/stylegan2-pytorch](https://codeload.github.com/rosinality/stylegan2-pytorch/tar.gz/bef283a1c24087da704d16c30abc8e36e63efa0e) |
| `ffhq.pt` | [FFHQ config F, mirrored by akhaliq](https://huggingface.co/akhaliq/jojogan-stylegan2-ffhq-config-f/resolve/992fd1a800980ec0440896efeb51ce38a2020d94/stylegan2-ffhq-config-f.pt) |
| `DeepSeek-V3.tgz` | [deepseek-ai/DeepSeek-V3](https://codeload.github.com/deepseek-ai/DeepSeek-V3/tar.gz/9b4e9788e4a3a731f7567338ed15d3ec549ce03b) |
| `02-fused-softmax.py` | [Triton softmax tutorial](https://raw.githubusercontent.com/triton-lang/triton/957fe92afcfb25412ac09ffb2a7aed7ae1911f33/python/tutorials/02-fused-softmax.py) |
| `03-matrix-multiplication.py` | [Triton matrix multiplication tutorial](https://raw.githubusercontent.com/triton-lang/triton/957fe92afcfb25412ac09ffb2a7aed7ae1911f33/python/tutorials/03-matrix-multiplication.py) |

The upstream Google Drive checkpoint link returned HTTP 404. The pinned 1024px mirror's SHA-256 matched its own Hugging Face metadata. A [second mirror](https://huggingface.co/ZeqiangLai/StyleGAN2/tree/bb4e00dc8ac0afbb9e0a5b6f72754c679673ee2e) listed a different digest. These tests do not establish that the two conversions are equivalent. Only weights loaded under `TORCH_FORCE_WEIGHTS_ONLY_LOAD=1` are used.

Also prepare the two comparison tool folders and archives from the [previous instructions](../round20/README.md#inputs), plus [Qwen's model.safetensors](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/resolve/7ae557604adf67be50417f59c2c2f167def9a775/model.safetensors) in `.cache/ports/qwen/`. Its hash is checked by [probes.py](probes.py).

## Current tests

Run in the repository root. Jobs use fresh processes, a per-job extension directory, CPU seed 108 and implicit MPS fallback disabled. These commands collect all three rounds. Raw results stay under `outputs/round21`.

```sh
python -B validation/round21/run.py final:style,fixed,softmax,gemm,quant:cpu,source,dynamic
python -B validation/round21/run.py rev:quant,gemm,softmax,fixed:dynamic,source repeat:fixed,softmax,gemm,quant:source,dynamic
python -B validation/round21/run.py compare:style,quant,softmax,gemm:mpsify,TorchDevice
```

* `style` runs upstream `generate.py --pics 1 --size 1024 --ckpt ...` and checks MPS layers, parameters, outputs and the PNG. Cross-device RNG streams differ. The `fixed` harness instead loads the same unmodified Generator, generates the latent on CPU, disables noise randomization and checks every forward. Its median uses five synchronized calls after two warmups. The PSNR uses a data range of 2 after clipping both FP32 tensors to [−1, 1].
* `softmax` and `gemm` extract the original imports and JIT definitions, excluding outer autotuning, launchers, vendor detection and plots. The GEMM activation is empty and the supplied tiles are 64×32×32 with four row tiles per group. Inputs cover tail tiles, strided rows and a transposed right operand. The first series in each timing array is the translated kernel including the output copy. The second is the equivalent native operation returning a fresh tensor. Order alternates across two warmups and eight timed calls per path.
* `quant` imports the unchanged inference modules. We call `model.linear` with each upstream implementation setting and a float32 default output dtype. Both Qwen weight matrices come from layer zero. The test uses the first 32 embedding rows as synthetic inputs, block-quantizes the weights on CPU and compares to CPU products of decoded values. The edge case has 131 output channels and a zero activation row. The separate FP32 comparison uses the original unquantized operands. Only the FP8 setting is timed, including activation encoding, scale application and decoding.

## Baseline and regression records

The `before` tag uses a local copy of the previous [round 20 runtime](../../evidence/round20/results.json) in `.cache/round21/before/metalport`. The baseline command was `python -B validation/round21/run.py before:style,quant,softmax,gemm:source,mpsify,TorchDevice`. The comparison tools do not import MetalPort.

The earlier project replay uses [round 19 regress.py](../round19/regress.py) with `OUT` set to `ROOT/'outputs/round21'`, `after-splat` replaced by `after-tiles`, and the destination changed to `evidence/round21/regression.json`. Keep the original runtime snapshots, output folders and earlier regression caches when reproducing the exact aggregate. After that replay, run the following.

```sh
python -B validation/round19/run.py aftertiles:tiny,tiny2,cuda,splat:source,dynamic
python -B validation/round20/run.py aftertiles:spy,depth,dino,add_kernel,_fg_kernel,_exact_forward_kernel:source,dynamic
python -B validation/round21/score.py
```

The scorer verifies saved artifact hashes, allows small absolute differences for atomic interpolation, checks numerical errors against the previous Triton results and writes [results.json](../../evidence/round21/results.json). Each wall clock includes imports, setup, checks and every repeat. Peak process RSS does not measure total GPU allocation.
