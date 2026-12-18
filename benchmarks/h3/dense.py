"""Compare tiled dense attention and decoder layout with the preceding H3 paths."""
import argparse
import json
from pathlib import Path

if __package__:
    from .transfer import measure, wan_inputs
else:
    from transfer import measure, wan_inputs


def transformer(root, n, repeats):
    from metalport.h3 import _Transformer, mx
    from metalport.mlx_dense import padded_attention
    from metalport.mlx_ops import full_attention_by_head
    from metalport.mlx_packed import prepare_qkv

    net = _Transformer(root, optimized=True)
    x = mx.random.normal((1, n, 5376)).astype(mx.bfloat16)
    qkv, delta = net._linear_parts("blocks.0.attn.qkv_proj", x)
    qw, kw = (net.weights[f"blocks.0.attn.{key}_norm.weight"] for key in ("q", "k"))
    phase = mx.random.uniform(-3.14, 3.14, shape=(n, 96))
    cos, sin = (f(phase).astype(qkv.dtype) for f in (mx.cos, mx.sin))
    mx.eval(qkv, delta, qw, kw, cos, sin)

    def prepare(pad):
        return prepare_qkv(qkv, qw, kw, cos, sin, delta=delta, pad64=pad)

    return measure(lambda: full_attention_by_head(*prepare(False)),
                   lambda: padded_attention(*prepare(True), n), repeats)


def decoder(root, repeats):
    from metalport.h3 import _decoder, _VideoSwiGLU, _VideoAttention, mx
    from metalport.mlx_ops import InputMajorLinear

    model, _, _ = _decoder(root, False)
    blocks = model.decoder.transformer_blocks
    for block in blocks:
        block.attn = _VideoAttention(block.attn)
        block.ff.net[0] = _VideoSwiGLU(block.ff.net[0])
    original = [block.ff.net[2] for block in blocks]
    transposed = [InputMajorLinear(layer) for layer in original]
    tile = mx.random.normal((1, 7, 16, 16, 24)).astype(mx.float16)
    mx.eval(tile, [layer.weight for layer in transposed])

    def run(layers):
        for block, layer in zip(blocks, layers):
            block.ff.net[2] = layer
        return model.decoder(model.post_quant_conv(tile))

    return measure(lambda: run(original), lambda: run(transposed), repeats)


def wan(path, n, repeats):
    import mlx.core as mx
    from metalport.mlx_dense import padded_attention
    from metalport.mlx_ops import full_attention_by_head
    inputs = wan_inputs(path, n)

    def candidate():
        # Include the cost of explicit padding for producers without fused QKV.
        padded = [mx.pad(x.swapaxes(1, 2), [(0, 0), (0, 0), (0, -n % 64), (0, 0)]).swapaxes(1, 2)
                  for x in inputs]
        return padded_attention(*padded, n)

    return measure(lambda: full_attention_by_head(*inputs), candidate, repeats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--h3", type=Path, help="MLX-Serve H3 pack directory")
    parser.add_argument("--wan", type=Path, help="FastWan transformer safetensors")
    parser.add_argument("--rows", type=int, default=15442)
    parser.add_argument("--repeats", type=int, default=6)
    args = parser.parse_args()
    if not (args.h3 or args.wan) or args.repeats < 2 or not 10000 <= args.rows <= 32767:
        parser.error("Supply a checkpoint, at least two repeats and 10,000–32,767 rows")
    import mlx.core as mx
    from metalport.mlx_dense import available
    if (args.h3 and not available(mx.bfloat16)) or (args.wan and not available(mx.float16)):
        parser.error("The installed stack did not pass the tiled attention checks")
    mx.set_cache_limit(768 << 20)
    mx.random.seed(42)
    result = dict(device=mx.device_info()["device_name"], mlx=mx.__version__, seed=42,
                  rows=args.rows, repeats=args.repeats)
    if args.h3:
        result["h3_prepare_and_attention"] = transformer(args.h3, args.rows, args.repeats)
        mx.clear_cache()
        result["decoder_tile"] = decoder(args.h3, args.repeats)
        mx.clear_cache()
    if args.wan:
        result["fastwan_attention"] = wan(args.wan, args.rows, args.repeats)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
