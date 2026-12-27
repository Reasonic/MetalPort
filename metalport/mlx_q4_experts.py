"""Optional MLX SwiGLU evaluation for resident group-64 affine Q4 experts."""


def _ordered(x, routes, gate, up, down, group):
    import mlx.core as mx

    ids = routes.reshape(-1)
    if group:
        order = mx.argsort(ids)
        experts = ids[order]
        rows = order // routes.shape[-1]
    else:
        experts = ids
        rows = mx.arange(ids.size, dtype=mx.uint32) // routes.shape[-1]

    # Keep MLX on the same reduction path even when the weights are ordered.
    # The sorted_indices fast path may change BF16 results at larger sizes.
    kwargs = dict(rhs_indices=experts, group_size=64, bits=4, mode="affine")
    g = mx.gather_qmm(x[:, None, :], *gate, lhs_indices=rows, **kwargs)
    u = mx.gather_qmm(x[:, None, :], *up, lhs_indices=rows, **kwargs)
    hidden = (g * mx.sigmoid(g)) * u
    y = mx.gather_qmm(hidden, *down, **kwargs)
    if group:
        y = y[mx.argsort(order)]
    return y.reshape(*routes.shape, -1)


def routed_q4_swiglu(x, routes, gate, up, down, *, reuse=False, paired=False):
    """Return [token, slot, output] in original router order, before mixing.

    Use BF16 x [tokens, features] and uint32 routes [tokens, slots]. Each
    projection is (uint32 packed bank, BF16 scales, BF16 biases) with expert
    as its first axis. The caller owns router selection and final weighting.
    With reuse=True group large batches by expert, keeping the original
    assignment order for small workloads. Bounds validation synchronizes.
    paired=True with reuse=True requests the optional M2 paired projection.
    Ineligible sizes and devices retain the original reuse schedule.
    """
    import mlx.core as mx

    if type(reuse) is not bool or type(paired) is not bool or (paired and not reuse):
        raise ValueError("Expected Boolean flags and reuse=True for paired projection")
    if (
        x.dtype != mx.bfloat16
        or routes.dtype != mx.uint32
        or x.ndim != 2
        or routes.ndim != 2
        or routes.shape[0] != x.shape[0]
        or not 0 < routes.size < 2**31
        or x.shape[-1] == 0
    ):
        raise ValueError("Expected BF16 inputs and aligned nonempty uint32 routes")

    def shape(proj):
        w, s, b = proj
        if (
            w.ndim != 3
            or min(w.shape) < 1
            or w.dtype != mx.uint32
            or s.dtype != mx.bfloat16
            or b.dtype != s.dtype
            or s.shape != b.shape
            or w.shape[-1] % 8
            or s.shape != (*w.shape[:-1], w.shape[-1] // 8)
        ):
            raise ValueError("Expected a group-64 affine Q4 expert bank")
        return w.shape[0], w.shape[1], w.shape[2] * 8

    ne, h, k = shape(gate)
    de, output, dk = shape(down)
    if shape(up) != (ne, h, k) or k != x.shape[-1] or de != ne or dk != h:
        raise ValueError("Incompatible expert projections")
    if mx.max(routes).item() >= ne:
        raise ValueError("Route outside expert bank")
    if paired:
        from .mlx_q4_pairs import _paired, eligible

        if eligible(mx, routes.size, ne, k, h, output):
            return _paired(x, routes, gate, up, down)
    return _ordered(x, routes, gate, up, down, reuse and routes.size >= 256)


def try_routed_q4_swiglu(x, routes, gate, up, down, *, paired=False):
    """Return None for small batches so the existing caller stays on its own path.

    Use only with the group-64 affine layout and math of routed_q4_swiglu.
    Avoid even a host bounds synchronization when declining work.
    """
    if routes.size < 256:
        return None
    return routed_q4_swiglu(x, routes, gate, up, down, reuse=True, paired=paired)
