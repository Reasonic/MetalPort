"""Standalone llm.c device entries. Bind exactly the same bodies on both GPUs."""

import re
import numpy as np
import torch


def extract(raw, name):
    start = raw.index("__global__ void " + name + "(")
    depth = 0
    for m in re.finditer(r"//[^\n]*|/\*.*?\*/|[{}]", raw[start:], re.S):
        if m[0] == "{":
            depth += 1
        if m[0] == "}":
            depth -= 1
            if depth == 0:
                return raw[start : start + m.end()]
    raise ValueError(name)


def compile_kernel(raw, name, device):
    from panel import source

    code = 'extern "C" ' + extract(raw, name)
    if "floatX" in code:
        code = "typedef float floatX;\n" + code
        if "GELU_SCALING_FACTOR" in code:
            (macro,) = (
                line
                for line in raw.splitlines()
                if line.startswith("#define GELU_SCALING_FACTOR ")
            )
            code = macro + "\n" + code
    if name == "softmax_forward_kernel3":
        for text, func in [
            (raw, "warpReduceMax"),
            (source("common.h"), "warpReduceSum"),
        ]:
            start = text.index("__device__ float " + func + "(")
            code = text[start : text.index("\n}", start) + 2] + "\n" + code
    if device == "cuda":
        import cupy as cp

        header = "#ifndef FLT_MAX\n#define FLT_MAX 3.402823466e+38F\n#endif\n#ifndef INFINITY\n#define INFINITY __int_as_float(0x7f800000)\n#endif\n"
        if "GELU_SCALING_FACTOR" in code:
            header += "#ifndef M_PI\n#define M_PI 3.14159265358979323846\n#endif\n"
        if "cooperative_groups" in code:
            header = "#include <cooperative_groups.h>\n#include <cooperative_groups/reduce.h>\n"
            fn = cp.RawKernel(
                header + code, name, backend="nvcc", options=("-std=c++17",)
            )
        else:
            fn = cp.RawKernel(header + code, name)
        fn.compile()
    else:
        from metalport.compiler import cuda

        fn = cuda(code, name)

    def launch(config, args):
        grid, block, shared = config

        def arg(i, v):
            if device == "mps":
                return torch.from_numpy(v).to("mps") if isinstance(v, np.ndarray) else v
            if isinstance(v, np.ndarray):
                return cp.asarray(v)
            if i == 4 and name == "adamw_kernel1":
                return np.int64(v)
            return np.int32(v) if type(v) is int else np.float32(v)

        # Trailing guards are outside the logical dimensions.
        params = [
            arg(
                i,
                np.pad(v.flatten(), (0, 32), constant_values=-91)
                if isinstance(v, np.ndarray)
                else v,
            )
            for i, v in enumerate(args)
        ]
        if device == "cuda":
            fn(grid, block, tuple(params), shared_mem=shared)
        else:
            fn.launch(grid, block, params, shared_mem=shared)
        got = {}
        for j, t in enumerate(args):
            if isinstance(t, np.ndarray):
                values = (
                    cp.asnumpy(params[j])
                    if device == "cuda"
                    else params[j].cpu().numpy()
                )
                assert (values[t.size :] == -91).all()
                got[j] = values[: t.size].reshape(t.shape)
        return got

    return launch


def vectors(file, name, step, rng):
    B, T, H, D = (
        (1, 2, 1, 2)[step],
        (3, 5, 8, 13)[step],
        (1, 2, 3, 2)[step],
        (4, 5, 8, 16)[step],
    )
    N, C, V = B * T, H * D, (7, 16, 35, 67)[step]

    def x(*dims):
        return rng.integers(-64, 65, dims, dtype=np.int32).astype(np.float32) / 128

    def out(*dims):
        return np.full(dims, -91, np.float32)

    def dz(*dims):
        return np.zeros(dims, np.float32)

    def cfg(n):
        return ((n + 31) // 32,), (32,), 0

    def sm(a):
        w = np.exp(a.astype(float) - a.max(-1, keepdims=True))
        return w / w.sum(-1, keepdims=True)

    if file.startswith("attention"):
        qkv = x(B, T, 3, H, D)
        q, k, v = qkv.transpose(2, 0, 3, 1, 4).copy().astype(float)
        mask = np.triu(np.ones((T, T), bool), 1)
        scores = x(B, H, T, T)
        att = sm(np.where(mask, -np.inf, scores)).astype(np.float32)
        if "query_key" in name:
            result = np.where(
                mask, -np.inf, (np.einsum("bhid,bhjd->bhij", q, k)) / np.sqrt(D)
            )
            return cfg(scores.size), [out(*scores.shape), qkv, B, T, C, H], {0: result}
        if "attention_softmax" in name:
            return cfg(N * H), [out(*scores.shape), scores, B, T, H], {0: att}
        if "value" in name:
            return (
                cfg(N * H),
                [out(B, T, H, D), att, qkv, B, T, C, H],
                {0: (np.einsum("bhij,bhjd->bhid", att, v)).transpose(0, 2, 1, 3)},
            )
        if name == "permute_kernel":
            return (
                cfg(q.size),
                [out(*q.shape) for _ in range(3)] + [qkv, B, T, H, D],
                {0: q, 1: k, 2: v},
            )
        if name == "unpermute_kernel":
            return (
                cfg(q.size),
                [q.astype(np.float32), out(B, T, H, D), B, T, H, D],
                {1: q.transpose(0, 2, 1, 3)},
            )
        if name == "scale_kernel":
            return (
                cfg(scores.size),
                [scores, 0.375, B, H, T],
                {0: np.where(mask, -np.inf, scores * 0.375)},
            )
        assert name == "softmax_autoregressive_backward_kernel1"
        dy = x(*scores.shape)
        a = att.astype(float)
        return (
            cfg(T),
            [dz(*a.shape), dy, att, B, T, C, H],
            {0: a * (dy - (a * dy).sum(-1, keepdims=True)) / np.sqrt(D)},
        )
    if file == "softmax_forward.cu":
        a = x(N, V) * (1, 8, 64, 16)[step]
        grid = (
            ((N,), (32,), 128 if name.endswith("2") else 0)
            if name[-1] in "23"
            else cfg(N)
        )
        return grid, [out(N, V), a, N, V], {0: sm(a)}
    coop = name in ("layernorm_forward_kernel3", "layernorm_forward_kernel4")
    if coop or name in ("mean_kernel", "rstd_kernel", "normalization_kernel"):
        C = (7, 32, 71, 129)[step]
    a, w, b = x(N, C), x(C), x(C)
    if "layernorm" in file:
        u = a.astype(float)
        mu = u.mean(-1)
        r = (u.var(-1) + 1e-5) ** -0.5
        norm = (u - mu[:, None]) * r[:, None]
        if name == "mean_kernel":
            return ((N,), (64,), 256), [out(N), a, N, C, 64], {0: mu}
        if name == "rstd_kernel":
            return (
                ((N,), (64,), 256),
                [out(N), a, mu.astype(np.float32), N, C, 64],
                {0: r},
            )
        if name == "normalization_kernel":
            return (
                ((N,), (C,), 0),
                [
                    out(N, C),
                    a,
                    mu.astype(np.float32),
                    r.astype(np.float32),
                    w,
                    b,
                    B,
                    T,
                    C,
                ],
                {0: norm * w + b},
            )
        if "forward" in name:
            warps = (1, 2, 4, 2)[step]
            return (
                ((N // warps,), (32 * warps,), 0) if coop else cfg(N),
                [out(N, C), out(N), out(N), a, w, b, N, C],
                {0: norm * w + b, 1: mu, 2: r},
            )
        dy = x(N, C)
        g = dy.astype(float) * w
        dx = (
            g - g.mean(1, keepdims=True) - norm * (norm * g).mean(1, keepdims=True)
        ) * r[:, None]
        return (
            cfg(N),
            [
                dz(N, C),
                dz(C),
                dz(C),
                dy,
                a,
                w,
                mu.astype(np.float32),
                r.astype(np.float32),
                B,
                T,
                C,
            ],
            {0: dx, 1: (dy * norm).sum(0), 2: dy.sum(0)},
        )
    ids = rng.integers(0, V, N, dtype=np.int32)
    if "crossentropy" in file:
        probs = sm(x(N, V)).astype(np.float32)
        if "backward" in name:
            dy = x(N)
            return (
                cfg(N * V),
                [dz(N, V), dy, probs, ids, B, T, V],
                {0: (probs - np.eye(V)[ids]) * dy[:, None]},
            )
        return (
            cfg(N),
            [out(N), probs, ids, B, T, V],
            {0: -np.log(probs[np.arange(N), ids].astype(float))},
        )
    if name == "encoder_backward_kernel1":
        ids %= 3
        ref = np.zeros((V, C))
        np.add.at(ref, ids, a)
        return (
            cfg(N * C),
            [dz(V, C), dz(T, C), a, ids, B, T, C],
            {0: ref, 1: a.reshape(B, T, C).sum(0)},
        )
    if name == "matmul_forward_kernel1":
        weights = x(V, C)
        bias = x(V)
        return (
            (((N + 7) // 8, (V + 7) // 8), (8, 8), 0),
            [out(N, V), a, weights, bias, N, C, V],
            {0: np.einsum("ij,kj->ik", a.astype(float), weights) + bias},
        )
    if name == "add_bias":
        return cfg(1), [a, b, B, T, C], {0: a + b}
    assert name == "adamw_kernel1"
    g, m, v = x(N, C), x(N, C), np.abs(x(N, C))
    lr, b1, b2, c1, c2, eps, wd = 0.001, 0.9, 0.999, 0.1, 0.001, 1e-7, 0.01
    mm = b1 * m.astype(float) + (1 - b1) * g.astype(float)
    vv = b2 * v.astype(float) + (1 - b2) * g.astype(float) ** 2
    ref = a - lr * ((mm / c1) / (np.sqrt(vv / c2) + eps) + wd * a)
    return (
        cfg(N * C),
        [a, g, m, v, N * C, lr, b1, b2, c1, c2, eps, wd],
        {0: ref, 2: mm, 3: vv},
    )
