"""Paired group-64 affine Q4 projection on validated MLX/Metal configurations."""

from functools import lru_cache
from pathlib import Path


def eligible(mx, count, experts, width, hidden, output):
    # Each lane handles 16 values. Bound every flattened Metal index and
    # the largest one-dimensional thread grid before dispatching.
    capacity = (count + experts) // 2
    return (
        count >= max(1024, 4 * experts)
        and width % 512 == hidden % 512 == 0
        # MLX can use a different reduction for 4-aligned but non-8-aligned
        # output widths (observed at 516). Keep those on the original path.
        and output % 8 == 0
        and capacity * max(hidden, output) * 8 < 2**31
        and count * max(width, hidden, output) < 2**31
        and experts * hidden * max(width, output) // 8 < 2**31
        and mx.__version__ == "0.32.5"
        and mx.default_device() == mx.gpu
        and mx.device_info().get("device_name") == "Apple M2"
    )


@lru_cache(maxsize=1)
def _kernels():
    import mlx.core as mx

    # Reserve one possible hole per expert before dividing by two. Consecutive
    # pairs in an expert have consecutive destinations. Between experts the
    # additional hole keeps an odd tail from sharing a destination with the
    # next head. Store index + 1 so zero always means an unused tile.
    schedule = mx.fast.metal_kernel(
        name="mp_q4_schedule",
        input_names=["ids"],
        output_names=["starts"],
        source="""
        const uint e = thread_position_in_grid.x;
        const uint n = uint(ids_shape[0]);
        uint a = 0, b = n;
        while (a < b) {
            const uint mid = (a+b)/2;
            if (ids[mid] < e) a = mid+1;
            else b = mid;
        }
        for (uint i = a; i < n && ids[i] == e; i += 2)
            starts[(i+e)/2] = i+1;
        """,
    )
    # The affine bias contribution uses the same 16-feature sum for every
    # output row. Compute it once per source row, before routing or fan-out.
    sums = mx.fast.metal_kernel(
        name="mp_q4_sums",
        input_names=["x"],
        output_names=["dc"],
        source="""
        const uint group = thread_position_in_grid.x;
        float sum = 0;
        #pragma unroll
        for (uint k = 0; k < 4; ++k) {
            const uint at = group*16 + k*4;
            const float4 v = float4(x[at], x[at+1], x[at+2], x[at+3]);
            sum += ((v.x+v.y)+v.z)+v.w;
        }
        dc[group] = sum;
        """,
    )
    project = mx.fast.metal_kernel(
        name="mp_q4_pair",
        input_names=["inp", "wt", "sc", "bi", "ids", "order", "starts", "row_sums"],
        output_names=["out"],
        source=Path(__file__).with_suffix(".metal").read_text(),
        compile_options={"math_mode": "safe"},
    )
    return schedule, sums, project


def _paired(x, routes, gate, up, down):
    """Validated inputs only. Reuse one schedule for all three projections."""
    import mlx.core as mx

    schedule, sums, project = _kernels()
    flat = routes.reshape(-1)
    order = mx.argsort(flat)
    ids = flat[order]
    experts = gate[0].shape[0]
    capacity = (ids.size + experts) // 2
    starts = schedule(
        inputs=[ids],
        grid=(experts, 1, 1),
        threadgroup=(min(experts, 64), 1, 1),
        output_shapes=[(capacity,)],
        output_dtypes=[mx.uint32],
        init_value=0,
    )[0]

    def prepare(v):
        count = v.size // 16
        return sums(
            inputs=[v],
            grid=(count, 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(count,)],
            output_dtypes=[mx.float32],
        )[0]

    def apply(v, dc, bank, restore=False):
        h = bank[0].shape[1]
        return project(
            inputs=[v, *bank, ids, order, starts, dc],
            template=[
                ("H", h),
                ("K", v.shape[-1]),
                ("TOP", routes.shape[-1]),
                ("DOWN", restore),
            ],
            grid=(capacity * h * 8, 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(ids.size, h)],
            output_dtypes=[mx.bfloat16],
        )[0]

    shared = prepare(x)
    g = apply(x, shared, gate)
    u = apply(x, shared, up)
    hidden = (g * mx.sigmoid(g)) * u
    return apply(hidden, prepare(hidden), down, True).reshape(*routes.shape, -1)
