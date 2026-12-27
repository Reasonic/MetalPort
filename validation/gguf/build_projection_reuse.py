"""Validation only. Time eight serialized products for one weight preparation."""

from .build_moe import build_variants, replace_once
from .build_prefill import HOST
from .build_projection_stage import HASHES, patch_sources as stage
from .build_projection_stream import patch_sources as stream

MODES = (
    "repeat_control",
    "repeat_codes128",
    "repeat_local128",
    "repeat_stream64",
    "repeat_stream2",
)


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    name = mode.removeprefix("repeat_")
    src = (stream if name.startswith("stream") else stage)(raw, name)
    # Deliberately repeat only the multiply. Reuse one initialized panel
    # inside this operation, with no assumption about inter-graph lifetime.
    s = src[HOST]
    start = s.index("static int ggml_metal_op_mul_mat_impl(")
    end = s.index("\nint ggml_metal_op_mul_mat(", start)
    body = s[start:end]
    lines = [
        line
        for line in body.splitlines()
        if "ggml_metal_encoder_dispatch_threadgroups(enc," in line
        and ("ne11 + nr1" in line or ("ne01+" in line and "ne11+" in line))
    ]
    if len(lines) != (1 if name == "control" else 2):
        raise ValueError("Unexpected product dispatch")
    for line in lines:
        body = replace_once(
            body,
            line,
            """
        for (int trial=0; trial<8; ++trial) {
            if (trial) ggml_metal_encoder_memory_barrier(enc);
"""
            + line
            + """
        }""",
        )
    src[HOST] = s[:start] + body + s[end:]
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
