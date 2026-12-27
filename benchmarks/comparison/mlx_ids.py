"""Greedy Qwen4 comparison with external PLE tables and no prompt reuse.

Usage: python mlx_ids.py MODEL_DIR CASES_JSON CASE [CASE ...]
Run only on immutable trusted local files, with an idle GPU. The temporary
hard-linked view must live on the same filesystem as the source weights.
"""

import json
import os
import sys
import tempfile
import time
from contextlib import redirect_stdout
from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_flatten
from mlx_lm.models.cache import make_prompt_cache
from mlx_vlm.models.qwen4_exp import ple_storage
from mlx_vlm.utils import load_model


def request(model, item):
    ids = item["ids"]
    cache = make_prompt_cache(model)
    x = mx.array([ids], mx.int32)
    mx.eval(x)
    mx.synchronize()
    out = []
    start = time.perf_counter()
    pos = 0
    while len(ids) - pos > 1024:
        model(x[:, pos : pos + 1024], cache=cache, skip_logits=True)
        mx.eval([v.state for v in cache if v is not None])
        pos += 1024
    x = x[:, pos:]
    for step in range(item["limit"]):
        y = model(x, cache=cache, logits_to_keep=1)
        x = mx.argmax(y.logits[:, -1, :], axis=-1, keepdims=True)
        mx.eval(x)
        out.append(int(x.item()))
        if not step:
            first = time.perf_counter() - start
        if out[-1] in (248046, 248044):
            break
    mx.synchronize()
    return dict(
        tokens=out,
        seconds=time.perf_counter() - start,
        ttft=first,
        cached=0,
        mlx_peak=mx.get_peak_memory(),
    )


def main():
    source = Path(sys.argv[1]).resolve()
    data = json.loads(Path(sys.argv[2]).read_text())
    # mlx-vlm 0.8.3 knows the generic affine reader but lacks this descriptor.
    ple_storage._QUANTIZATION_LAYOUTS.setdefault(
        (4, 64, "affine"), (("weight", "U32"), ("scales", "BF16"), ("biases", "BF16"))
    )
    mx.set_cache_limit(256 << 20)
    with tempfile.TemporaryDirectory(dir=source.parent, prefix="mlx-test-") as tmp:
        view = Path(tmp) / "model"
        ple_storage.prepare_external_ple_model(source, view, cache_rows=0)
        options = {}
        cache_mib = int(os.environ.get("BENCH_MLX_EXPERT_MIB", "0"))
        if cache_mib:
            from mlx_vlm.moe_offload import repack

            if not 256 <= cache_mib <= 16384:
                raise ValueError("Invalid MLX expert cache size")
            # Keep the same depth as the initial view for the relative PLE paths.
            bounded = Path(tmp) / "offload"
            with redirect_stdout(sys.stderr):
                repack(str(view), str(bounded), resident_shard_gb=1.0)
            view = bounded
            options["expert_cache_gb"] = cache_mib * 2**20 / 1e9
        with redirect_stdout(sys.stderr):
            model = load_model(view, lazy=True, trust_remote_code=False, **options)
        if cache_mib:
            store = model.moe_offload_store
            if store._budget != cache_mib * 2**20 or len(store._maps) != 40:
                raise RuntimeError("Incomplete Qwen4 expert store")
        lm = model.language_model
        params = [v for _, v in tree_flatten(lm.parameters())]
        for j in range(0, len(params), 128):
            mx.eval(params[j : j + 128])
        mx.synchronize()
        for name in sys.argv[3:]:
            print(
                json.dumps(
                    dict(name=name, mlx_expert_mib=cache_mib, **request(lm, data[name]))
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
