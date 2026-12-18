"""Compare stock MLX and MetalPort 4-bit matmul on local checkpoint weights."""
import argparse
import json
from pathlib import Path

if __package__:
    from .transfer import measure
else:
    from transfer import measure


def projection(params, rows, repeats):
    import mlx.core as mx
    from metalport.mlx_q4 import try_q4_matmul

    w, scales, biases = params
    x = mx.random.normal((1, rows, w.shape[1] * 8)).astype(mx.bfloat16)
    mx.eval(x, w, scales, biases)

    def stock():
        return mx.quantized_matmul(x, w, scales, biases, bits=4, group_size=64)

    def candidate():
        y = try_q4_matmul(x, w, scales, biases)
        if y is None:
            raise RuntimeError(f"No optimized path for {x.shape} by {w.shape}")
        return y

    entry = measure(stock, candidate, repeats)
    entry["input_width"] = x.shape[-1]
    return entry


def packed(path, names, rows, repeats):
    import mlx.core as mx
    weights = mx.load(str(path))
    results = {}
    for name in names:
        params = [weights[name + "." + suffix] for suffix in ("weight", "scales", "biases")]
        results[name] = projection(params, rows, repeats)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--h3", type=Path, help="MLX-Serve H3 pack with Qwen3-VL encoder")
    parser.add_argument("--wan", type=Path, help="FastWan Diffusers transformer safetensors file")
    parser.add_argument("--block", type=int, default=0, help="H3 transformer block")
    parser.add_argument("--rows", type=int, default=15442, help="H3 packed token count")
    parser.add_argument("--repeats", type=int, default=6)
    args = parser.parse_args()
    if not (args.h3 or args.wan) or args.repeats < 2:
        parser.error("Supply --h3 or --wan and at least two repetitions")
    if not 2048 <= args.rows <= 32767 or not 0 <= args.block < 50:
        parser.error("Use 2048–32767 H3 rows and block 0–49")
    import mlx.core as mx
    from metalport.mlx_q4 import available
    if not available():
        parser.error("This stack did not pass the MetalPort Q4 hardware and numerical checks")
    mx.random.seed(42)
    mx.set_cache_limit(768 << 20)
    result = dict(device=mx.device_info()["device_name"], mlx=mx.__version__,
                  repeats=args.repeats, seed=42, group_size=64, bits=4)
    if args.h3:
        layers = ("attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2")
        result["h3"] = packed(args.h3 / "transformer.safetensors",
                              [f"blocks.{args.block}." + key for key in layers],
                              args.rows, args.repeats)
        mx.clear_cache()
        result["qwen3_vl"] = packed(args.h3 / "text_encoder.safetensors",
                                    ["model.layers.0." + key for key in
                                     ("self_attn.o_proj", "mlp.up_proj", "mlp.down_proj")],
                                    4096, args.repeats)
        mx.clear_cache()
    if args.wan:
        # Both paths use this one quantization. FastWan generation stays FP16.
        weight = mx.load(str(args.wan))["blocks.0.ffn.net.2.weight"]
        params = mx.quantize(weight.astype(mx.bfloat16), group_size=64, bits=4)
        result["fastwan_requantized"] = projection(params, 4096, args.repeats)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
