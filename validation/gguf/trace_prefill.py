"""Build a diagnostic b13044 Metal library and attribute formerly unlabelled work."""

from .build_fusion_v5 import HEADER, TABLE
from .build_moe import build_variants, replace_once
from .build_prefill import CONTEXT, SPLIT, TIMING, instrument
from . import build_sparse_v9 as packed


# Only split the old 'other' intervals, respecting structural fusion boundaries.
# Keep empty nodes next to an adjacent interval with the same original label.
DETAIL = """
                if (sample && i0 >= legacy_end) {
                    legacy_group = mp_group(gf->nodes[i0]);
                    legacy_end = i0 + ggml_metal_fusion_max(gf, i0);
                    while (legacy_end < gf->n_nodes && !strcmp(legacy_group, mp_group(gf->nodes[legacy_end]))) {
                        legacy_end += ggml_metal_fusion_max(gf, legacy_end);
                    }
                    legacy_end = MIN(legacy_end, gf->n_nodes);
                }
                const char * group = legacy_group;
                if (sample) {
                    i1 = legacy_end;
                    if (!strcmp(group, "other")) {
                        i1 = MIN(i0 + mp_first_span(gf, i0), legacy_end);
                        while (i1 < legacy_end && ggml_op_is_empty(gf->nodes[i1]->op)) ++i1;
                    }
                }
"""

LABEL = r"""
                    if (sample || audit) {
                        // idx and res refer to the encoder's nonempty node list.
                        const struct ggml_tensor * t = NULL;
                        for (int j = 0; j < res; ++j) {
                            while (raw < i1 && (ggml_op_is_empty(gf->nodes[raw]->op) ||
                                                ggml_is_empty(gf->nodes[raw]))) ++raw;
                            GGML_ASSERT(raw < i1);
                            const struct ggml_tensor * next = gf->nodes[raw++];
                            if (j == 0) t = next;
                            if (ops.length) [ops appendString:j ? @"~" : @"+"];
                            [ops appendFormat:@"%s", ggml_op_desc(next)];
                        }
                        if (idx == 0) {
                            [dims appendFormat:@"%lldx%lldx%lldx%lld", (long long)t->ne[0], (long long)t->ne[1],
                                    (long long)t->ne[2], (long long)t->ne[3]];
                            for (int j = 0; j < 3 && t->src[j]; ++j) {
                                const struct ggml_tensor * src = t->src[j];
                                [dims appendFormat:@"/%s:%lldx%lldx%lldx%lld", ggml_type_name(src->type),
                                        (long long)src->ne[0], (long long)src->ne[1],
                                        (long long)src->ne[2], (long long)src->ne[3]];
                            }
                        }
                    }
"""

COMPLETE = r"""
                if (audit) {
                    fprintf(stderr, "MPAUDIT %d %d %d %d %s\n", graph_id, i0, i1, gf->n_nodes,
                        ops.length ? ops.UTF8String : "EMPTY");
                    [ops release];
                    [dims release];
                }
                if (sample) {
                    const int sample_id = graph_id, start = i0, stop = i1, size = gf->n_nodes;
                    [cmd_buf addCompletedHandler:^(id<MTLCommandBuffer> done) {
                        fprintf(stderr, "MPTRACE %d %d %d %d %s %s %s %.6f\n",
                            sample_id, start, stop, size, group,
                            ops.length ? ops.UTF8String : "EMPTY",
                            dims.length ? dims.UTF8String : "-",
                            (done.GPUEndTime - done.GPUStartTime)*1e3);
                    }];
                    [ops release];
                    [dims release];
                }
"""


def trace(source):
    source = replace_once(instrument(source), SPLIT, DETAIL)
    marker = "            if (gf->n_nodes > 4000) { ++graph_id; }"
    source = replace_once(
        source,
        marker,
        marker
        + """
            int legacy_end = 0;
            const char * legacy_group = NULL;
            const bool audit = gf->n_nodes > 4000 && graph_id <= 16 && graph_id % 4 == 3;""",
    )
    loop = "                for (int idx = 0; idx < ggml_metal_op_n_nodes(ctx_op); ++idx) {"
    source = replace_once(
        source,
        loop,
        "                int raw = i0;\n"
        "                NSMutableString * ops = sample || audit ? [NSMutableString new] : nil;\n"
        "                NSMutableString * dims = sample || audit ? [NSMutableString new] : nil;\n"
        + loop,
    )
    advance = "                    idx += res - 1;"
    source = replace_once(source, advance, LABEL + advance)
    return replace_once(source, TIMING, COMPLETE)


def patch_sources(original, mode):
    if mode != "trace":
        raise ValueError(mode)
    result = packed.patch_sources(original, "packed")
    result[CONTEXT] = trace(result[CONTEXT])
    # fusion_max may concatenate adjacent independent patterns. Keep the original
    # for scheduling and limit the diagnostic helper to one structural pattern.
    decl = "int ggml_metal_fusion_max(const struct ggml_cgraph * gf, int idx);"
    result[HEADER] = replace_once(
        result[HEADER],
        decl,
        decl + "\n" + decl.replace("ggml_metal_fusion_max", "mp_first_span"),
    )
    table = result[TABLE]
    helper = table[table.index("int ggml_metal_fusion_max(") :]
    helper = replace_once(helper, "ggml_metal_fusion_max", "mp_first_span")
    result[TABLE] += "\n" + replace_once(helper, "i_f += len;", "i_f += len; break;")
    return result


if __name__ == "__main__":
    build_variants(("trace",), packed.HASHES, patch_sources)
