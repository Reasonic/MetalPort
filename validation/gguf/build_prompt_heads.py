"""Bound live registers and specialize addressing on the eight-head prompt path."""

from textwrap import indent
from .build_expert_banks import HASHES, patch_sources as banks
from .build_moe import build_variants, replace_once
from .build_prefill import VEC

MODES = ("eight", "heads4", "values4", "address", "rolled", "compact")


def four_heads(body):
    # Complete the original block scan and merge for one half of the heads
    # before computing the other. Do not split the key reduction.
    body = body.replace("[Q]", "[4]").replace("< Q;", "< 4;")
    body = replace_once(body, "q + h*args.nb02", "q + (base+h)*args.nb02")
    body = replace_once(body, "+ iq2 + h;", "+ iq2 + base + h;")
    return (
        """
                #pragma clang loop unroll(disable)
                for (short base = 0; base < 8; base += 4) {
                    FOR_UNROLL (short h = 0; h < 4; ++h) {
                        S[h] = 0.0f;
                        M[h] = -FLT_MAX/2;
                    }
"""
        + indent(body, "    ")
        + "\n                }\n"
    )


def four_values(body):
    start = body.index("                    float4 values[Q][2] = {};")
    end = body.index("\n                }", start)
    values = body[start:end].replace("[Q]", "[4]").replace("< Q;", "< 4;")
    values = values.replace("prob[h]", "prob[base+h]").replace(
        "result[h]", "result[base+h]"
    )
    return (
        body[:start]
        + """                    #pragma clang loop unroll(disable)
                    for (short base = 0; base < 8; base += 4) {
"""
        + indent(values, "    ")
        + "\n                    }"
        + body[end:]
    )


def address(body):
    start = body.index("                    const uint kpos")
    end = body.index("\n                }", start)
    core = body[start:end]
    # Specialize the packed block once. Keep 64-bit strides for other caches.
    packed = core
    wide = core
    for name, stride in (("kpos", "nb11"), ("vpos", "nb21")):
        old = f"args.mp_packed ? row*uint(args.{stride}) : row"
        packed = replace_once(packed, old, f"row*uint(args.{stride})")
        wide = replace_once(wide, old, "row")
        old = f"args.mp_packed ? ulong(pos) : pos*args.{stride}"
        packed = replace_once(packed, old, "ulong(pos)")
        wide = replace_once(wide, old, f"pos*args.{stride}")
    return (
        body[:start]
        + "                    if (args.mp_packed) {\n"
        + indent(packed, "    ")
        + "\n                    } else {\n"
        + indent(wide, "    ")
        + "\n                    }"
        + body[end:]
    )


def apply(src, mode):
    s = src[VEC]
    start = s.index("                // One sparse mask row")
    end = s.index("                return;", start)
    body = s[start:end]
    if mode == "heads4":
        body = four_heads(body)
    if mode == "values4":
        body = four_values(body)
    if mode in ("rolled", "compact"):
        # A rolled V loop has fewer simultaneous values in flight.
        pos = body.index("float4 values[Q][2]")
        body = body[:pos] + replace_once(
            body[pos:], "#pragma unroll 4", "#pragma clang loop unroll(disable)"
        )
    if mode in ("address", "compact"):
        body = address(body)
    src[VEC] = s[:start] + body + s[end:]
    return src


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    return apply(banks(raw, "eight"), mode)


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
