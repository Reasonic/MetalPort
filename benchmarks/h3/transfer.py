"""Offline, matched operator tests using local H3, FastWan and Qwen checkpoints."""
import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter


def measure(reference, candidate, repeats):
    """Compare materialized FP16 or BF16 outputs, then alternate timing order."""
    import mlx.core as mx
    a, b = reference(), candidate()
    mx.eval(a, b)
    def verify(x, y):
        if (x.shape != y.shape or x.dtype != y.dtype or x.dtype not in (mx.float16, mx.bfloat16)
                or not mx.all(mx.isfinite(x)).item()
                or not mx.array_equal(x.view(mx.uint16), y.view(mx.uint16)).item()):
            raise ArithmeticError("Output is nonfinite or differs from the reference")

    if isinstance(a, tuple):
        for x, y in zip(a, b, strict=True):
            verify(x, y)
        result = dict(shapes=[t.shape for t in a], dtype=str(a[0].dtype), identical_bits=True)
        del x, y
    else:
        verify(a, b)
        result = dict(shape=a.shape, dtype=str(a.dtype), identical_bits=True)
    del a, b
    times = [[], []]
    for i in range(repeats):
        for k in (i % 2, 1 - i % 2):
            start = perf_counter()
            mx.eval((reference, candidate)[k]())
            times[k].append((perf_counter() - start) * 1000)
    result.update(baseline_ms=times[0], candidate_ms=times[1],
                  baseline_median_ms=median(times[0]), candidate_median_ms=median(times[1]))
    return result


def h3(path, repeats):
    """Time the long sequence route and adapter fusions with block-zero weights."""
    from metalport.h3 import _Transformer, mx
    from metalport.mlx_ops import adapter_swiglu, attention, dense_self_attention, swiglu
    from metalport.mlx_packed import prepare_qkv
    model = _Transformer(path)
    n = 15442
    x = mx.random.normal((1, n, 5376)).astype(mx.bfloat16)
    qkv, delta = model._linear_parts("blocks.0.attn.qkv_proj", x)
    qw, kw = [model.weights[f"blocks.0.attn.{k}_norm.weight"] for k in ("q", "k")]
    phase = mx.random.uniform(-3.14, 3.14, shape=(n, 96))
    args = (qw, kw, mx.cos(phase).astype(x.dtype), mx.sin(phase).astype(x.dtype))
    mx.eval(qkv, delta, args)

    def packed(fused):
        return (prepare_qkv(qkv, *args, delta=delta) if fused
                else prepare_qkv(qkv + delta, *args))

    before, after = packed(False), packed(True)
    if not all(mx.array_equal(a.view(mx.uint16), b.view(mx.uint16)).item()
               for a, b in zip(before, after)):
        raise ArithmeticError("Adapter QKV output differs from the reference")
    del before
    sdpa = measure(lambda: attention(*after).reshape(1, n, -1),
                   lambda: dense_self_attention(*after).reshape(1, n, -1), repeats)
    combined = measure(lambda: attention(*packed(False)).reshape(1, n, -1),
                       lambda: dense_self_attention(*packed(True)).reshape(1, n, -1), repeats)
    del after, qkv, delta
    base, update = model._linear_parts("blocks.0.mlp.fc1", x)
    mx.eval(base, update)
    gate = measure(lambda: swiglu(*mx.split(base + update, 2, axis=-1)),
                   lambda: adapter_swiglu(*mx.split(base, 2, axis=-1), *mx.split(update, 2, axis=-1)),
                   repeats)
    return dict(attention=sdpa, qkv_and_attention=combined, adapter_swiglu=gate)


def wan_inputs(path, n=15442):
    """Build head-major FastWan block-zero projections once, outside the timer."""
    import mlx.core as mx
    from metalport.mlx_ops import rotary
    weights = mx.load(str(path))
    x = mx.random.normal((1, n, 1536)).astype(mx.float16)
    phase = mx.random.uniform(-3.14, 3.14, shape=(1, n, 1, 64))
    cos, sin = mx.cos(phase), mx.sin(phase)
    inputs = []
    for key in "qkv":
        name = "blocks.0.attn1.to_" + key
        w, bias = (weights[name + suffix].astype(x.dtype) for suffix in (".weight", ".bias"))
        y = mx.addmm(bias, x, w.T)
        if key != "v":
            norm = weights["blocks.0.attn1.norm_" + key + ".weight"].astype(x.dtype)
            y = mx.fast.rms_norm(y, norm, 1e-6)
        y = y.reshape(1, n, 12, 128)
        if key != "v":
            y = rotary(y, cos, sin)
        inputs.append(mx.contiguous(y.swapaxes(1, 2)).swapaxes(1, 2))
    mx.eval(inputs)
    return inputs


def wan(path, repeats):
    """Time full self-attention on head-major FastWan block-zero projections."""
    from metalport.mlx_ops import attention, dense_self_attention
    inputs = wan_inputs(path)
    shape = (1, inputs[0].shape[1], 1536)
    return measure(lambda: attention(*inputs).reshape(shape),
                   lambda: dense_self_attention(*inputs).reshape(shape), repeats)


def qwen(path, repeats):
    """Time gate activation on real first-layer projections, with and without a test adapter."""
    import mlx.core as mx
    import mlx.nn as nn
    from metalport.mlx_ops import adapter_swiglu, swiglu
    weights = mx.load(str(path))
    x = weights["model.embed_tokens.weight"][:4096][None]
    scale = weights["model.layers.0.input_layernorm.weight"]
    x = mx.fast.rms_norm(x, scale, 1e-6)
    gate, up = (x @ weights[f"model.layers.0.mlp.{key}_proj.weight"].T for key in ("gate", "up"))
    mx.eval(gate, up)

    def delta():
        a = (mx.random.normal((64, x.shape[-1])) * 0.01).astype(x.dtype)
        b = (mx.random.normal((up.shape[-1], 64)) * 0.01).astype(x.dtype)
        return (x @ a.T) @ b.T

    dg, du = delta(), delta()
    mx.eval(dg, du)
    return dict(hidden_size=x.shape[-1],
                swiglu=measure(lambda: nn.silu(gate) * up, lambda: swiglu(gate, up), repeats),
                synthetic_rank64=measure(lambda: nn.silu(gate + dg) * (up + du),
                                         lambda: adapter_swiglu(gate, up, dg, du), repeats))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--h3", type=Path, help="MLX-Serve FL2VA 4-bit pack directory")
    parser.add_argument("--wan", type=Path)
    parser.add_argument("--qwen", type=Path, nargs="+")
    parser.add_argument("--repeats", type=int, default=8)
    args = parser.parse_args()
    if args.repeats < 2 or not (args.h3 or args.wan or args.qwen):
        parser.error("Supply at least one checkpoint and two or more repeats")
    import mlx.core as mx
    from metalport.mlx_rotary import supported
    mx.random.seed(42)
    mx.set_cache_limit(768 << 20)
    report = dict(mlx=mx.__version__, device=mx.device_info()["device_name"], seed=42)
    if args.h3 or args.wan:
        report["per_head_enabled"] = mx.default_device() == mx.gpu and supported()
    if args.h3:
        report["h3"] = h3(args.h3, args.repeats)
        mx.clear_cache()
    if args.wan:
        report["wan_attention"] = wan(args.wan, args.repeats)
    if args.qwen:
        report["qwen"] = [qwen(path, args.repeats) for path in args.qwen]
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
