"""Rectangular FP32 attention with explicitly checked partial tiles."""

import triton
import triton.language as tl


@triton.jit
def edge_attention(
    Q, K, V, Output, M, N, D: tl.constexpr, S: tl.constexpr, scale, CAUSAL: tl.constexpr
):
    start = tl.program_id(0) * 16
    q = tl.make_block_ptr(Q, (M, D), (D, 1), (start, 0), (16, D), (1, 0))
    k = tl.make_block_ptr(K, (N, D), (D, 1), (0, 0), (64, D), (1, 0))
    v = tl.make_block_ptr(V, (N, D), (D, 1), (0, 0), (64, D), (1, 0))
    dst = tl.make_block_ptr(Output, (M, D), (S, 1), (start, 0), (16, D), (1, 0))
    x = tl.load(q, boundary_check=(0,), padding_option="zero")
    y = tl.load(k, boundary_check=(0,), padding_option="zero")
    z = tl.load(v, boundary_check=(0,), padding_option="zero")
    scores = tl.dot(x, tl.trans(y), allow_tf32=False) * scale
    cols = tl.arange(0, 64)
    rows = start + tl.arange(0, 16)
    scores = tl.where(cols[None, :] < N, scores, float("-inf"))
    if CAUSAL:
        scores = tl.where(rows[:, None] >= cols[None, :], scores, float("-inf"))
    u = tl.exp(scores - tl.max(scores, 1)[:, None])
    p = u / tl.sum(u, 1)[:, None]
    out = tl.dot(p, z, allow_tf32=False)
    tl.store(dst, out, boundary_check=(0,))


@triton.jit
def stream_attention(
    Q, K, V, Output, M, N, D: tl.constexpr, S: tl.constexpr, scale, CAUSAL: tl.constexpr
):
    start = tl.program_id(0) * 16
    q = tl.make_block_ptr(Q, (M, D), (D, 1), (start, 0), (16, D), (1, 0))
    k = tl.make_block_ptr(K, (N, D), (D, 1), (0, 0), (64, D), (1, 0))
    v = tl.make_block_ptr(V, (N, D), (D, 1), (0, 0), (64, D), (1, 0))
    dst = tl.make_block_ptr(Output, (M, D), (S, 1), (start, 0), (16, D), (1, 0))
    x = tl.load(q, boundary_check=(0,), padding_option="zero")
    rows = start + tl.arange(0, 16)
    peak = tl.full((16,), float("-inf"), tl.float32)
    denom = tl.zeros((16,), dtype=tl.float32)
    acc = tl.zeros((16, D), dtype=tl.float32)
    for pos in range(0, N, 64):
        y = tl.load(k, boundary_check=(0,), padding_option="zero")
        z = tl.load(v, boundary_check=(0,), padding_option="zero")
        scores = tl.dot(x, tl.trans(y), input_precision="ieee") * scale
        cols = pos + tl.arange(0, 64)
        scores = tl.where(cols[None, :] < N, scores, float("-inf"))
        if CAUSAL:
            scores = tl.where(rows[:, None] >= cols[None, :], scores, float("-inf"))
        new_peak = tl.maximum(peak, tl.max(scores, 1))
        adjust = tl.exp(peak - new_peak)
        p = tl.exp(scores - new_peak[:, None])
        denom = denom * adjust + tl.sum(p, 1)
        acc = tl.dot(p, z, acc * adjust[:, None], input_precision="ieee")
        peak = new_peak
        k = tl.advance(k, (64, 0))
        v = tl.advance(v, (64, 0))
    tl.store(dst, acc / denom[:, None], boundary_check=(0,))


@triton.jit
def retained_attention(
    Q, K, V, Output, M, N, D: tl.constexpr, S: tl.constexpr, scale, CAUSAL: tl.constexpr
):
    start = tl.program_id(0) * 16
    q = tl.make_block_ptr(Q, (M, D), (D, 1), (start, 0), (16, D), (1, 0))
    k = tl.make_block_ptr(K, (N, D), (D, 1), (0, 0), (64, D), (1, 0))
    v = tl.make_block_ptr(V, (N, D), (D, 1), (0, 0), (64, D), (1, 0))
    dst = tl.make_block_ptr(Output, (M, D), (S, 1), (start, 0), (16, D), (1, 0))
    x = tl.load(q, boundary_check=(0,), padding_option="zero")
    y = tl.load(k, boundary_check=(0,), padding_option="zero")
    z = tl.load(v, boundary_check=(0,), padding_option="zero")
    scores = tl.dot(x, tl.trans(y), allow_tf32=False) * scale
    cols = tl.arange(0, 64)
    rows = start + tl.arange(0, 16)
    scores = tl.where(cols[None, :] < N, scores, float("-inf"))
    if CAUSAL:
        scores = tl.where(rows[:, None] >= cols[None, :], scores, float("-inf"))
    # Keep singleton axes throughout the softmax. The online path uses exp2.
    peak = tl.max(scores, axis=-1, keep_dims=True)
    u = tl.exp2((scores - peak) * 1.4426950408889634)
    p = u / tl.sum(u, axis=1, keep_dims=True)
    out = tl.dot(p, z, input_precision="ieee")
    tl.store(dst, out, boundary_check=(0,))
