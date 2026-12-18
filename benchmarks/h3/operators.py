"""Synchronized H3 projection and attention timings on real block weights."""
import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path(".cache/h3/serve"))
    parser.add_argument("--rows", type=int, default=15442)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--block", type=int, default=0)
    args = parser.parse_args()
    if not 16 <= args.rows <= 32767 or not 0 <= args.block < 50 or args.repeats < 1:
        parser.error("Use 16–32767 rows, block 0–49 and positive repeats")
    from metalport.h3 import _Transformer, mx
    from metalport.mlx_ops import attention
    from metalport.mlx_packed import prepare_qkv, split_rotary
    mx.random.seed(42)
    mx.set_cache_limit(1800 << 20)
    n = args.rows
    model = _Transformer(args.model)
    block = f"blocks.{args.block}."
    stats = dict(device=mx.device_info()["device_name"], mlx=mx.__version__,
                 nax_available=mx.metal.is_nax_available(), rows=n, block=args.block, results={})

    def measure(label, function, reference=None):
        mx.eval(function())
        times = []
        for _ in range(args.repeats):
            start = perf_counter()
            output = function()
            mx.eval(output)
            times.append((perf_counter() - start) * 1000)
        entry = dict(milliseconds=times, median_ms=median(times))
        if reference is not None:
            entry["equal"] = mx.array_equal(reference, output).item()
        stats["results"][label] = entry
        return output

    for layer in ("attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2"):
        w, s, b = [model.weights[block + layer + "." + k] for k in ("weight", "scales", "biases")]
        x = mx.random.normal((1, n, w.shape[1] * 8)).astype(mx.bfloat16)
        mx.eval(x, w, s, b)

        def unpack():
            return mx.dequantize(w, s, b, bits=4, group_size=64)

        ref = measure(layer + ".q4", lambda: mx.quantized_matmul(x, w, s, b, bits=4, group_size=64))
        measure(layer + ".unpack_gemm", lambda: x @ unpack().T, ref)
        dense = unpack()
        mx.eval(dense)
        measure(layer + ".gemm", lambda: x @ dense.T, ref)
        del ref, dense, x

    packed = mx.random.normal((1, n, 56 * 384)).astype(mx.bfloat16)
    qw, kw = (model.weights[block + "attn." + k + "_norm.weight"] for k in ("q", "k"))
    rope = tuple(mx.random.normal((n, 96)).astype(mx.bfloat16) for _ in range(2))
    mx.eval(qw, kw, rope, packed)

    def original():
        q, k, v = (x.reshape(1, n, 56, 128) for x in mx.split(packed, 3, axis=-1))
        q = split_rotary(mx.fast.rms_norm(q, qw, 1e-5), *rope)
        k = split_rotary(mx.fast.rms_norm(k, kw, 1e-5), *rope)
        return attention(q, k, v)

    ref = measure("norm_rope_attention", original)
    measure("head_major_attention", lambda: attention(*prepare_qkv(packed, qw, kw, *rope)), ref)
    print(json.dumps(stats, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
