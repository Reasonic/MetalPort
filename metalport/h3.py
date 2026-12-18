"""MiniMax H3 FL2VA text-to-video for the MLX-Serve group-64 q4 pack.

The transformer runs directly on the packed checkpoint. Qwen, latent geometry
and the two VAE module definitions come from the optional mlx-gen dependency.
"""
import gc
import json
from pathlib import Path
from time import perf_counter

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
import numpy as np

from . import mlx_dense
from .mlx_fusion import try_adapter, try_adapter_qkv, try_modulation
from .mlx_ops import InputMajorLinear, adapter_swiglu, attention, dense_self_attention, swiglu
from .mlx_packed import decoder_qk, packed_affine, packed_residual, prepare_qkv, split_rotary
from .mlx_q4 import try_q4_matmul


class _VideoSwiGLU(nn.Module):
    """The decoder stores value first, unlike the denoiser."""

    def __init__(self, layer):
        super().__init__()
        self.proj = layer.proj

    def __call__(self, x):
        up, gate = mx.split(self.proj(x), 2, axis=-1)
        return swiglu(gate, up)


class _VideoAttention(nn.Module):
    """Retain the trained projections and the decoder's 64-channel SDPA."""

    def __init__(self, layer):
        super().__init__()
        self.layer = layer

    def __call__(self, x, rotary_emb):
        layer = self.layer
        b, length, width = x.shape
        if (b != 1 or layer.dim_head != 64 or layer.eps != 1e-5
                or x.dtype != mx.float16 or rotary_emb[0].shape != (1, length, 1, 48)):
            return layer(x, rotary_emb)
        shape = (b, length, layer.heads, 64)
        q = decoder_qk(layer.to_q(x).reshape(shape), *rotary_emb)
        k = decoder_qk(layer.to_k(x).reshape(shape), *rotary_emb)
        v = layer.to_v(x).reshape(shape).swapaxes(1, 2)
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=0.125)
        return layer.to_out[0](out.swapaxes(1, 2).reshape(b, length, width))


def _read(root, name):
    return mx.load(str(Path(root) / (name + ".safetensors")))


def _text(root, prompt):
    from tokenizers import Tokenizer
    from mflux.models.minimax_h3.model.h3_text_encoder.qwen3_vl_text_model import Qwen3VLTextModel
    ids = Tokenizer.from_file(str(root / "tokenizer.json")).encode(prompt, add_special_tokens=False).ids
    if not 0 < len(ids) <= 8192:
        raise ValueError("Expected a prompt of 1–8192 tokens")
    model = Qwen3VLTextModel()
    weights = {k[6:]: v for k, v in _read(root, "text_encoder").items() if k.startswith("model.")}
    nn.quantize(model, group_size=64, bits=4,
                class_predicate=lambda path, layer: path + ".scales" in weights)
    model.load_weights(list(weights.items()), strict=True)
    del weights
    return model(mx.array([ids]), release_layers=True)


def _decoder(root, audio):
    from mflux.models.minimax_h3.model.h3_audio_vae.h3_audio_vae import H3AudioVAE
    from mflux.models.minimax_h3.model.h3_video_vae.h3_video_vae import H3VideoVAE
    from mflux.models.minimax_h3.weights.h3_weight_mapping import MiniMaxH3WeightMapping as mapping

    raw = _read(root, "audio_vae" if audio else "video_vae")
    mean = raw.pop("latents_mean").astype(mx.float32)
    std = raw.pop("latents_std").astype(mx.float32)
    if audio:
        model = H3AudioVAE()
        weights = mapping.convert_audio_vae_state(raw)
    else:
        model = H3VideoVAE()
        weights = {}
        for key, value in raw.items():
            if key.startswith(("encoder.", "quant_conv.")) or key == "decoder.mask_token":
                continue
            if ".attn.to_qkv." in key:
                # The VAE interleaves Q/K/V *inside* each of the 32 heads.
                heads = value.reshape(32, 3, 64, *value.shape[1:])
                for i, label in enumerate("qkv"):
                    target = key.replace(".to_qkv.", ".to_" + label + ".")
                    weights[target] = heads[:, i].reshape(2048, *value.shape[1:])
                continue
            if ".ff.w1." in key:
                value = mx.concatenate(mx.split(value, 2, axis=0)[::-1], axis=0)
            key = (key.replace("decoder.x_embedder.", "decoder.proj_in.")
                   .replace(".to_out.", ".to_out.0.").replace(".ff.w1.", ".ff.net.0.proj.")
                   .replace(".ff.w2.", ".ff.net.2."))
            weights[key] = mapping.video_vae_transform(value)
    # Require every decoder parameter, even though we omit the encoder.
    expected = {k: v.shape for k, v in tree_flatten(model.parameters())
                if not k.startswith(("encoder.", "quant_conv."))}
    for k, shape in expected.items():
        if k not in weights or weights[k].shape != shape:
            raise ValueError(f"Expected decoder tensor {k} with shape {shape}")
    model.load_weights([(k, weights[k]) for k in expected], strict=False)
    return model, mean, std


def _video(root, rows, frames, h, w, optimized=False, *, overlap=64, input_major=False):
    from mflux.models.minimax_h3.latent_creator.h3_layout import unpatchify_video_rows, PIXEL_MEAN, PIXEL_STD
    vae, mean, std = _decoder(root, False)
    vae.tile_sample_min_overlap_width = vae.tile_sample_min_overlap_height = overlap
    if optimized:
        for block in vae.decoder.transformer_blocks:
            block.attn = _VideoAttention(block.attn)
            block.ff.net[0] = _VideoSwiGLU(block.ff.net[0])
            if input_major:
                block.ff.net[2] = InputMajorLinear(block.ff.net[2])
    z = unpatchify_video_rows(rows, 24, frames, h, w, (1, 2, 2))
    z = z * std[None, :, None, None, None] + mean[None, :, None, None, None]
    pixels = vae.decode(z.astype(mx.float16))[0].transpose(1, 2, 3, 0).astype(mx.float32)
    pixels = pixels * mx.array(PIXEL_STD) + mx.array(PIXEL_MEAN)
    return np.array(mx.clip(pixels * 255 + 0.5, 0, 255).astype(mx.uint8))


def _audio(root, rows, samples):
    from mflux.models.minimax_h3.latent_creator.h3_layout import unpack_audio_rows
    vae, mean, std = _decoder(root, True)
    z = unpack_audio_rows(rows, 2, rows.shape[0] // 2)
    sound = vae.decode(z * std[None, :, None] + mean[None, :, None])[:, 0, :samples]
    return np.array(sound.transpose(1, 0).astype(mx.float32))


def _clocks(steps, shift):
    base = np.arange(steps, -1, -1, dtype=np.float64) / steps
    return 1 - shift * base / (1 + (shift - 1) * base)


def _check_adapter(adapter, blocks):
    # A missing pair would silently run the base projection during Turbo.
    targets = {f"{block}.{proj}" for block in [*blocks, "token_refiner.blocks.0", "token_refiner.blocks.1"]
               for proj in ("attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2")}
    targets.update(f"{block}.adaln_proj.linear" for block in [*blocks, "final_layer"])
    expected = {f"{name}.lora_{side}.weight" for name in targets for side in ("A", "B")}
    mismatch = expected.symmetric_difference(adapter)
    if mismatch:
        raise ValueError(f"Unexpected H3 Turbo adapter layout at {min(mismatch)}")


class _Transformer:
    """Fused QKV, gate-first SwiGLU and additive Turbo deltas in pack layout."""

    use_q4_rows = False

    def __init__(self, root, optimized=False):
        self.optimized = optimized
        self.use_q4_rows = optimized
        self.q4_row_calls = 0
        self.tiled_calls = 0
        self.use_tiled = optimized
        self.use_fusion = optimized
        self.queue_blocks = False
        self.fusions = dict(residual=0, swiglu=0, modulation=0, qkv=0)
        self.fused_calls = 0
        self.weights = _read(root, "transformer")
        self.adapter = _read(root, "turbo_lora")
        self.blocks = [f"blocks.{i}" for i in range(50)]
        _check_adapter(self.adapter, self.blocks)
        self.calls = 0

    def _projection(self, name, x):
        w = self.weights[name + ".weight"]
        if w.dtype == mx.uint32:
            x = x.astype(mx.bfloat16)
            scales, biases = self.weights[name + ".scales"], self.weights[name + ".biases"]
            y = try_q4_matmul(x, w, scales, biases) if self.use_q4_rows else None
            if y is None:
                y = mx.quantized_matmul(x, w, scales, biases, bits=4, group_size=64)
            else:
                self.q4_row_calls += 1
        else:
            y = x.astype(w.dtype) @ w.T
        if name + ".bias" in self.weights:
            y = y + self.weights[name + ".bias"]
        a = self.adapter.get(name + ".lora_A.weight")
        if a is not None:
            b = self.adapter[name + ".lora_B.weight"]
            return y, x.astype(a.dtype) @ a.T, b
        return y, None, None

    def _linear_parts(self, name, x):
        base, low, weight = self._projection(name, x)
        return base, None if low is None else (low @ weight.T).astype(base.dtype)

    def linear(self, name, x):
        base, delta = self._linear_parts(name, x)
        return base if delta is None else base + delta

    def norm(self, name, x):
        return mx.fast.rms_norm(x, self.weights[name + ".weight"], 1e-5)

    def _output(self, name, x, residual):
        if residual is None:
            return self.linear(name, x)
        base, low, weight = self._projection(name, x)
        if self.use_fusion and low is not None:
            value = try_adapter(base, low, weight, residual)
            if value is not None:
                self.fusions["residual"] += 1
                return value
        if low is not None:
            base = base + (low @ weight.T).astype(base.dtype)
        return packed_residual(*residual, base)

    def _modulate(self, name, x, ids, scale, shift):
        if self.use_fusion:
            value = try_modulation(x, self.weights[name + ".weight"], ids, scale, shift)
            if value is not None:
                self.fusions["modulation"] += 1
                return value
        return packed_affine(self.norm(name, x), ids, scale, shift)

    def attend(self, name, x, rope=None, residual=None):
        n = x.shape[1]
        qkv, low, weight = self._projection(name + ".qkv_proj", x)
        prepared = None
        tiled = (self.use_tiled and rope is not None and 10000 <= n <= 32767
                 and mlx_dense.available(qkv.dtype))
        if self.optimized and rope is not None:
            args = (self.weights[name + ".q_norm.weight"], self.weights[name + ".k_norm.weight"], *rope)
            if self.use_fusion and low is not None:
                prepared = try_adapter_qkv(qkv, low, weight, *args, pad64=tiled)
                if prepared is not None:
                    self.fusions["qkv"] += 1
        if prepared is None:
            delta = None if low is None else (low @ weight.T).astype(qkv.dtype)
            if self.optimized and rope is not None:
                prepared = prepare_qkv(qkv, *args, delta=delta, pad64=tiled)
        if prepared is None:
            if delta is not None:
                qkv = qkv + delta
            q, k, v = (part.reshape(1, n, 56, 128) for part in mx.split(qkv, 3, axis=-1))
            q = self.norm(name + ".q_norm", q)
            k = self.norm(name + ".k_norm", k)
            if rope is not None:
                q, k = split_rotary(q, *rope), split_rotary(k, *rope)
        else:
            self.fused_calls += 1
            q, k, v = prepared
        if rope is not None:
            self.calls += 1
        if tiled and prepared is not None:
            self.tiled_calls += 1
            value = mlx_dense.padded_attention(q, k, v, n)
        elif n >= 16:
            value = self._sdpa(q, k, v)
        else:
            value = mx.fast.scaled_dot_product_attention(
                q.swapaxes(1, 2), k.swapaxes(1, 2), v.swapaxes(1, 2),
                scale=128 ** -0.5).swapaxes(1, 2)
        return self._output(name + ".out_proj", value.reshape(1, n, -1), residual)

    def _sdpa(self, q, k, v):
        return dense_self_attention(q, k, v) if self.optimized else attention(q, k, v)

    def mlp(self, name, x, residual=None):
        base, low, weight = self._projection(name + ".fc1", x)
        if self.use_fusion and low is not None:
            fused = try_adapter(base, low, weight)
            if fused is not None:
                self.fusions["swiglu"] += 1
                return self._output(name + ".fc2", fused, residual)
        delta = None if low is None else (low @ weight.T).astype(base.dtype)
        if self.optimized and x.shape[1] >= 1024:
            gate, up = mx.split(base, 2, axis=-1)
            y = (swiglu(gate, up) if delta is None else
                 adapter_swiglu(gate, up, *mx.split(delta, 2, axis=-1)))
        else:
            gate, up = mx.split(base if delta is None else base + delta, 2, axis=-1)
            y = nn.silu(gate) * up
        return self._output(name + ".fc2", y, residual)

    def refine(self, features):
        x = self.linear("condition_proj", features)
        for i in range(2):
            name = f"token_refiner.blocks.{i}"
            x = x + self.attend(name + ".attn", self.norm(name + ".norm1", x))
            x = x + self.mlp(name + ".mlp", self.norm(name + ".norm2", x))
        return self.norm("token_refiner.final_norm", x)

    def modulation(self, clocks):
        # A single pass over the large modulation projections for the complete
        # schedule. Keep only tiny [time, modality, width] tables afterwards.
        freq = np.exp(-np.log(10000.) * np.arange(128) / 128)
        angles = clocks[:, None] * freq
        emb = mx.array(np.concatenate([np.cos(angles), np.sin(angles)], axis=1).astype("float32"))
        t = nn.silu(self.linear("time_embedder.proj_in", emb))
        t = nn.silu(self.linear("time_embedder.proj_out", t))
        tables = {}
        for block in self.blocks + ["final_layer"]:
            name = block + ".adaln_proj.linear"
            count = 2 if block == "final_layer" else 6
            table = self.linear(name, t).reshape(-1, count * 5376)
            tables[block] = mx.split(table, count, axis=1)
            mx.eval(tables[block])
            for weights in (self.weights, self.adapter):
                for key in [k for k in weights if k.startswith(name + ".")]:
                    del weights[key]
        return tables

    def predict(self, text, audio, video, rope, ids, tables, v_idx, a_idx):
        a = self.linear("audio_patch_proj", audio)
        v = self.linear("video_patch_proj", video)
        x = mx.concatenate([text, a[None].astype(text.dtype), v[None].astype(text.dtype)], axis=1)
        for index, name in enumerate(self.blocks):
            sa, ca, ga, sf, cf, gf = tables[name]
            y = self._modulate(name + ".norm1", x, ids, ca, sa)
            x = self.attend(name + ".attn", y, rope, residual=(x, ids, ga))
            y = self._modulate(name + ".norm2", x, ids, cf, sf)
            x = self.mlp(name + ".mlp", y, residual=(x, ids, gf))
            # Bound outstanding graphs. The two final blocks are consumed
            # by the prediction heads and synchronized at the step boundary.
            if self.queue_blocks and index % 4 != 3:
                mx.async_eval(x)
            else:
                mx.eval(x)
        shift, scale = tables["final_layer"]

        def head(kind, rows, idx):
            h = self.norm("final_layer.norm", rows)
            return self.linear("final_layer." + kind + "_out", h * (1 + scale[idx]) + shift[idx])

        first = text.shape[1]
        last = first + audio.shape[0]
        return head("video", x[0, last:], v_idx), head("audio", x[0, first:last], a_idx)


def _sample(root, features, h, w, frames, audio_len, steps, seed, stats, *, transformer=_Transformer):
    from mflux.models.minimax_h3.latent_creator.h3_layout import build_packed_sequence, TEXT_TAG
    layout = build_packed_sequence(np.full(features.shape[1], TEXT_TAG), frames, h, w, audio_len)
    tokens = layout.position_ids.shape[0]
    if tokens > 32767:
        raise ValueError("This H3 path supports at most 32767 packed tokens")
    stats["tokens"] = tokens
    net = transformer(root, stats["optimized"])
    net.queue_blocks = stats.get("queue_blocks", False)
    if stats.get("separate_adapters"):
        net.use_fusion = False
    if stats.get("stock_q4"):
        net.use_q4_rows = False
    if stats.get("previous_dense"):
        net.use_tiled = False
    tv, ta = _clocks(steps, 12), _clocks(steps, 3)
    clocks = np.unique(np.concatenate((tv[:-1], ta[:-1])))
    tables = net.modulation(clocks)
    text = net.refine(features)
    phase = (layout.position_ids[..., None] * net.weights["rope.inv_freq"]).reshape(tokens, -1)
    phase = mx.concatenate([phase, phase], axis=-1)
    rope = mx.cos(phase).astype(text.dtype), mx.sin(phase).astype(text.dtype)
    video = mx.random.normal((frames * (h // 2) * (w // 2), 96), key=mx.random.key(seed))
    audio = mx.random.normal((audio_len * 2, 32), key=mx.random.key(seed + 1))
    mx.eval(text, video, audio, rope)
    stats["steps_s"] = []
    for i in range(steps):
        start = perf_counter()
        vi, ai = int(np.searchsorted(clocks, tv[i])), int(np.searchsorted(clocks, ta[i]))
        ids = 3 * mx.where(layout.token_tags == 2, ai, vi) + layout.token_tags
        dv, da = net.predict(text, audio, video, rope, ids, tables, vi, ai)
        video = video + dv * float(tv[i + 1] - tv[i])
        audio = audio + da * float(ta[i + 1] - ta[i])
        mx.eval(video, audio)
        stats["steps_s"].append(perf_counter() - start)
        print(f"Step {i + 1}/{steps} took {stats['steps_s'][-1]:.2f} s", flush=True)
    stats["joint_attention_calls"] = net.calls
    stats["fused_qkv_calls"] = net.fused_calls
    stats["q4_row_calls"] = net.q4_row_calls
    stats["tiled_attention_calls"] = net.tiled_calls
    stats["fusions"] = net.fusions
    if not (mx.all(mx.isfinite(video)) & mx.all(mx.isfinite(audio))).item():
        raise ArithmeticError("Nonfinite H3 latents")
    return video, audio


def generate(model, *, prompt, width=864, height=480, num_frames=124, steps=4, seed=42,
             fast=False, turbo=True, optimized=None, stock_q4=False, previous_dense=False,
             separate_adapters=False, queue_blocks=False):
    """Return interleaved RGB8, signed stereo PCM16 at 32 kHz, and timings."""
    from mflux.models.minimax_h3.latent_creator.h3_layout import video_latent_num_frames, audio_latent_num_frames
    from mflux.models.minimax_h3.model.h3_precision import disable_tf32

    disable_tf32()
    root = Path(model)
    cfg = json.loads((root / "config.json").read_text())
    if (cfg.get("partition") != "fl2va" or cfg.get("model_type") != "minimax_h3"
            or cfg.get("sigma_shift_scales") != {"audio": 3, "video": 12}
            or cfg.get("quantization") != dict(group_size=64, bits=4, mode="affine")
            or cfg["transformer"]["num_layers"] != 50 or cfg["fps"] != 24):
        raise ValueError("Expected the MLX-Serve H3 FL2VA 4-bit pack")
    if steps != 4 or fast or not turbo:
        raise ValueError("Only four-step Turbo with full attention is supported")
    if width % 32 or height % 32 or min(width, height) < 64 or not 22 <= num_frames <= 345:
        raise ValueError("Use a multiple of 32 for each side and 17n+5 frames in [22,345]")
    if not 0 <= seed < 2**64 - 1:
        raise ValueError("Seed must fit in uint64 with room for seed+1")
    frames = video_latent_num_frames(num_frames)
    audio_len = audio_latent_num_frames(num_frames)
    h, w = height // 16, width // 16
    if frames * (h // 2) * (w // 2) + 2 * audio_len >= 32767:
        raise ValueError("Too many sequence rows for H3. Reduce the canvas or duration.")
    if optimized is None:
        from .mlx_packed import packed_available
        optimized = packed_available()
    from .mlx_rotary import supported
    input_major = bool(optimized and not previous_dense and min(h, w) >= 16 and supported())
    stats = {"mlx": mx.__version__, "device": mx.device_info()["device_name"],
             "optimized": optimized, "stock_q4": stock_q4, "previous_dense": previous_dense,
             "input_major_decoder": input_major, "separate_adapters": separate_adapters,
             "queue_blocks": queue_blocks}
    limit = mx.set_cache_limit(768 << 20)
    mx.reset_peak_memory()
    start = perf_counter()

    def mark(name, since):
        gc.collect()
        mx.synchronize()
        mx.clear_cache()
        stats[name + "_s"] = perf_counter() - since
        print(f"{name} took {stats[name + '_s']:.2f} s", flush=True)
        return perf_counter()

    try:
        features = _text(root, prompt)
        mx.eval(features)
        stats["prompt_tokens"] = features.shape[1]
        t = mark("text", start)
        video, audio = _sample(root, features, h, w, frames, audio_len, steps, seed, stats)
        del features
        t = mark("sampling", t)
        rgb = _video(root, video, frames, h, w, optimized=optimized, input_major=input_major)
        t = mark("video", t)
        waveform = _audio(root, audio, round(num_frames * 32000 / 24))
        if not np.isfinite(waveform).all():
            raise ArithmeticError("Nonfinite audio")
        pcm = np.rint(np.clip(waveform, -1, 1) * 32767).astype("<i2")
        mark("audio", t)
        stats["peak_mlx_bytes"] = mx.get_peak_memory()
        stats["request_s"] = perf_counter() - start
        return rgb.tobytes(), pcm.tobytes(), stats
    finally:
        mx.set_cache_limit(limit)
