"""Experimental IQ4_XS sharing. Rejected modes are for validation only."""

import re

from .build_decode_rows import MV
from .build_moe import build_variants, replace_once
from .build_prefill_v2 import MATMUL
from .build_short_q6 import HASHES

MODES = ("control", "shuffle", "table", "paired", "paired-shuffle", "paired-table")


def decode(body, method):
    if method == "shuffle":
        # All 32 lanes execute the same loop. A lane owns a codebook level.
        body = body.replace(
            "    float4 qf1, qf2;",
            """    float4 qf1, qf2;
    const float level = kvalues_iq4nl_f[tiisg%16];""",
        )
        body, n = re.subn(
            r"shmem_f32\[(q8\[\d\])\]", r"simd_shuffle(level, ushort(\1))", body
        )
        if n != 16:
            raise ValueError("Unexpected IQ4 lookup")
    if method == "table":
        for i in range(2):
            start = body.index(f"            aux32[0] = (q4[{i}]")
            end = body.index("            acc1 +=", start)
            body = (
                body[:start]
                + f"""            FOR_UNROLL (short j=0; j<4; ++j) {{
                const char2 q=mp_verify_iq4[uchar(q4[{i}] >> (8*j))];
                qf1[j]=float(q.x);
                qf2[j]=float(q.y);
            }}
"""
                + body[end:]
            )
    return body


def share(body):
    # Both tokens keep the original block traversal, summation order and
    # final SIMD tree. Only the decoded levels and scales are common.
    body = replace_once(body, "float2 mp_short_product", "float4 mp_shared_product")
    body = replace_once(
        body, "ushort tiisg) {", "ushort tiisg, device const float * other) {"
    )
    body = replace_once(
        body,
        "    float4 yl[4];",
        "    float4 yl[4], yr[4];\n    float right[2*NR0]={0.f};",
    )
    body = replace_once(
        body,
        "        yl[3] = y4[5];",
        """        yl[3] = y4[5];
        device const float4 * z4 = (device const float4 *)(other + ibl*QK_K + ib*32 + il*8);
        yr[0]=z4[0]; yr[1]=z4[4]; yr[2]=z4[1]; yr[3]=z4[5];""",
    )
    body = replace_once(
        body,
        "            float4 acc1 =",
        "            float4 b1 = {0.f}, b2 = {0.f};\n            float4 acc1 =",
    )

    def extra(m):
        line = m.group()
        return (
            line
            + "\n"
            + line.replace("acc1", "b1")
            .replace("acc2", "b2")
            .replace("yl[", "yr[")
            .replace("sumf[", "right[")
        )

    body, count = re.subn(
        r"^            (?:acc[12] \+= |sumf\[row\] \+= ).+$", extra, body, flags=re.M
    )
    if count != 6:
        raise ValueError("Unexpected expert reduction")
    return (
        body[: body.index("    float2 hold")]
        + """    return float4(simd_sum(sumf[0]),simd_sum(sumf[1]),
                  simd_sum(right[0]),simd_sum(right[1]));
}
"""
    )


def apply(src, mode):
    if mode not in MODES:
        raise ValueError(mode)
    if mode == "control":
        return src
    shader = src[MV]
    a = shader.index("template<int NR0>\ninline float2 mp_short_product")
    b = shader.index("kernel void kernel_mp_short_swiglu(", a)
    c = shader.index("\n}", b)
    method = mode.split("-")[-1]
    body = decode(shader[a:b], method)
    kernel = shader[b:c]
    header = ""
    if method == "table":
        table = src[MATMUL]
        start = table.index("constexpr constant static char2 mp_iq4_pairs[256]")
        header = (
            table[start : table.index(";", start) + 1].replace(
                "mp_iq4_pairs", "mp_verify_iq4"
            )
            + "\n"
        )
    if method in ("shuffle", "table"):
        kernel = replace_once(
            kernel,
            """    if (sg == 0) scratch[lane] = kvalues_iq4nl_f[lane%16];
    threadgroup_barrier(mem_flags::mem_threadgroup);
""",
            "",
        )
    if mode.startswith("paired"):
        # The existing fusion checks four tokens with eight slots each.
        # Matched slots split their four output rows across the two owners.
        # A lone occurrence keeps the usual two rows per SIMD group.
        header += share(body)
        kernel = replace_once(
            kernel,
            "    const float2 products =",
            """    if (match) {
        const uint peer = odd ? 31u-clz(earlier) : ctz(later);
        const device float * left = (device const float *)(input + (slot/8)*a.nb12);
        const device float * right = (device const float *)(input + (peer/8)*a.nb12);
        const ulong shift = sg*(a.nb01/sizeof(block_iq4_xs));
        const float4 v = mp_shared_product<1>(a,gptr+shift,left,scratch,uptr+shift,lane,right);
        if (!lane) {
            output[ulong(slot)*a.ne0+row+sg] = (v.x/(1.0f+exp(-v.x)))*v.y;
            output[ulong(peer)*a.ne0+row+sg] = (v.z/(1.0f+exp(-v.z)))*v.w;
        }
        return;
    }
    const float2 products =""",
        )
    src[MV] = shader[:a] + header + body + kernel + shader[c:]
    return src


def patch_sources(raw, mode):
    from .build_engine import shared_sources

    return apply(shared_sources(raw, "q5four"), mode)


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
