# Mamba-2 on the M5

Use the [Mamba 2.2.4 archive](https://codeload.github.com/state-spaces/mamba/tar.gz/95d8aba8a8c75aedcaa6143713b11e745e7cd0d9) as `.cache/round28/mamba.tgz` and the [130M weights](https://huggingface.co/state-spaces/mamba2-130m/tree/3a5aea0c25d0fb43cc360e2c2aac82c26e3eed49) as `pytorch_model.bin` and `config.json` alongside it. The [runner](run.py) checks all three digests, verifies Python files against the archive and checks checkpoint globals before weights-only loading. Reuse the [round 18 tokenizer and models](../../experiments/next/round18/README.md), [vision controls](../round19/README.md) and [competitor checkouts](../round20/README.md). The previous local package belongs in `.cache/round28/before/metalport` with [round 27 hashes](../../evidence/round27/results.json).

```sh
mkdir -p outputs/round28 evidence/round28
export PYTORCH_ENABLE_MPS_FALLBACK=0
python -B validation/round28/run.py initial:cpu:full initial:cpu:cli initial:before:cli initial:mpsify:cli initial:TorchDevice:cli
python -B validation/round28/run.py initial:source:full initial:source:cli initial:dynamic:full initial:dynamic:cli b:dynamic:cli b:source:cli c:source:cli c:dynamic:cli
python -B experiments/next/round18/run.py scan28 lm other
python -B validation/round19/run.py scan28:tiny,tiny2:source,dynamic
PYTHONPATH=.cache/wan-mlx:.cache/t2v-env:. python -B -m unittest discover -s tests -v > outputs/round28/tests.log 2>&1
python -B validation/round28/score.py
```

Use fresh output folders for new measurements. Existing CLI statuses are skipped. The [historical report](../../evidence/round28/results.json) pins the tested runtime and test count. Each FP16 process runs one warmup and three timed generations with a hook copying the last logit vector on device. The upstream script reports the rounded mean. Full FP32 forwards use the same weights, two prompts and four alternating timed pairs after warmup, with and without cache allocation. The CPU control uses the plain Torch recurrence. The [independent tests](../../tests/test_grouped_scan.py) use FP64 for operator checks. No CUDA reference or graph replay was measured.
