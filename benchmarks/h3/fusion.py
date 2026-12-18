"""Verify and time the final adapter matmul and its consumer on local MLX weights."""
import argparse
import json
from pathlib import Path

if __package__:
    from .transfer import measure
else:
    from transfer import measure


def activation(base, low, weight, repeats):
    import mlx.core as mx
    from metalport.mlx_fusion import try_adapter
    from metalport.mlx_ops import adapter_swiglu

    mx.eval(base, low, weight)

    def separate():
        return adapter_swiglu(*mx.split(base, 2, axis=-1), *mx.split(low @ weight.T, 2, axis=-1))

    if try_adapter(base, low, weight) is None:
        raise RuntimeError("The adapter projection did not pass dispatch checks")
    return measure(separate, lambda: try_adapter(base, low, weight), repeats)


def h3(path, rows, block, repeats):
    import mlx.core as mx
    from metalport.h3 import _Transformer
    from metalport.mlx_fusion import try_adapter, try_adapter_qkv, try_modulation
    from metalport.mlx_packed import packed_affine, packed_residual, prepare_qkv

    net = _Transformer(path, optimized=True)
    prefix = f"blocks.{block}."

    def random(*shape):
        return mx.random.normal(shape).astype(mx.bfloat16)

    x = random(1, rows, 5376)
    ids = mx.arange(rows) % 21
    scale, shift, gate = mx.split(random(21, 3 * 5376), 3, axis=-1)
    norm = net.weights[prefix + "norm1.weight"]
    mx.eval(x, ids, scale, shift, gate, norm)
    if try_modulation(x, norm, ids, scale, shift) is None:
        raise RuntimeError("The modulation path is unavailable")
    modulation = measure(lambda: packed_affine(mx.fast.rms_norm(x, norm, 1.e-5), ids, scale, shift),
                         lambda: try_modulation(x, norm, ids, scale, shift), repeats)
    skip = (x, ids, gate)
    base, low, w = net._projection(prefix + "attn.out_proj", random(1, rows, 7168))
    mx.eval(base, low, w)
    if try_adapter(base, low, w, skip) is None:
        raise RuntimeError("The residual path is unavailable")
    residual = measure(lambda: packed_residual(*skip, base + low @ w.T),
                       lambda: try_adapter(base, low, w, skip), repeats)
    del base, low, w
    base, low, w = net._projection(prefix + "attn.qkv_proj", x)
    qw, kw = (net.weights[prefix + f"attn.{key}_norm.weight"] for key in ("q", "k"))
    angle = mx.random.uniform(-3.14, 3.14, shape=(rows, 96))
    args = (qw, kw, mx.cos(angle).astype(x.dtype), mx.sin(angle).astype(x.dtype))
    pad = rows >= 10000
    mx.eval(base, low, w, args)
    if try_adapter_qkv(base, low, w, *args, pad64=pad) is None:
        raise RuntimeError("The QKV path is unavailable")
    qkv = measure(lambda: prepare_qkv(base, *args, delta=low @ w.T, pad64=pad),
                  lambda: try_adapter_qkv(base, low, w, *args, pad64=pad), repeats)
    del base, low, w
    return dict(modulation=modulation, residual=residual, qkv=qkv,
                swiglu=activation(*net._projection(prefix + "mlp.fc1", x), repeats))


def qwen(path, rank, repeats):
    """Use real first-layer projections and a synthetic shared low-rank adapter."""
    import mlx.core as mx
    weights = mx.load(str(path))
    x = weights["model.embed_tokens.weight"][:4096][None]
    x = mx.fast.rms_norm(x, weights["model.layers.0.input_layernorm.weight"], 1.e-6)
    w = mx.concatenate([weights[f"model.layers.0.mlp.{key}_proj.weight"]
                        for key in ("gate", "up")], axis=0)
    a = (mx.random.normal((rank, x.shape[-1])) * .01).astype(x.dtype)
    b = (mx.random.normal((w.shape[0], rank)) * .01).astype(x.dtype)
    return dict(hidden=x.shape[-1], rank=rank, swiglu=activation(x @ w.T, x @ a.T, b, repeats))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--h3", type=Path)
    parser.add_argument("--qwen", type=Path, nargs="+")
    parser.add_argument("--rows", type=int, default=15442)
    parser.add_argument("--block", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()
    if not (args.h3 or args.qwen) or args.repeats < 2:
        parser.error("Supply local weights and at least two repeats")
    if not 1024 <= args.rows <= 32767 or not 0 <= args.block < 50:
        parser.error("Use 1,024–32,767 rows and block 0–49")
    import mlx.core as mx
    mx.set_cache_limit(768 << 20)
    mx.random.seed(42)
    report = dict(device=mx.device_info()["device_name"], mlx=mx.__version__, seed=42,
                  rows=args.rows, block=args.block, repeats=args.repeats)
    if args.h3:
        report["h3"] = h3(args.h3, args.rows, args.block, args.repeats)
        mx.clear_cache()
    if args.qwen:
        report["qwen_with_test_adapter"] = [qwen(path, rank, args.repeats)
                                            for path in args.qwen for rank in (64, 128)]
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
