"""Quality probe only, no speed: what does it cost to skip a prompt token's least important experts?

keepN: t_expert_any:expertAny, but the weighted sum of prompt batches uses only the N largest of the 8
weights. ...Norm scales them up to the old total. All products are still computed, so the time says nothing.
cutP: skips weights below P percent of the token's largest one, scaled up like Norm.
"""
from . import build_t_expert_any as base
from .build_moe import build_variants, replace_once
from .build_prefill_v2 import MATMUL

KEEP = {"keep7": (7, 0), "keep6": (6, 0), "keep7Norm": (7, 0), "keep6Norm": (6, 0), "keep5Norm": (5, 0), "cut10": (8, 10), "cut20": (8, 20), "cut30": (8, 30)}
MODES = tuple(KEEP)
HASHES = base.HASHES


def patch_sources(raw, mode):
    keep, cut = KEEP[mode]
    src = base.patch_sources(raw, "expertAny")
    norm = mode.endswith("Norm") or cut
    src[MATMUL] = replace_once(src[MATMUL], "    for (int e = 0; e < a.z; ++e) sum += float4(x[e*width])*w[e];\n", f"""    float all = 0, used = 0, top = 0;
    for (int e = 0; e < a.z; ++e) top = max(top, w[e]);
    for (int e = 0; e < a.z; ++e) {{
        int rank = 0;
        for (int i = 0; i < a.z; ++i) rank += w[i] > w[e] || (w[i] == w[e] && i < e);
        all += w[e];
        if (rank >= {keep} || w[e] < {cut/100}f*top) continue;
        used += w[e];
        sum += float4(x[e*width])*w[e];
    }}
""" + ("    if (used > 0) sum *= all/used;\n" if norm else ""))
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
