"""Split a current verification build at structural fusion boundaries for GPU timing."""

from .build_engine import shared_sources
from .build_fusion_v5 import HEADER, TABLE
from .build_moe import build_variants, replace_once
from .build_prefill import CONTEXT
from .build_short_q6 import HASHES
from .trace_prefill import trace, DETAIL

MODES = ("control", "components")

SELECT = r"""
            static int serial=0;
            static int seen[5]={};
            const int graph_id=++serial;
            int width=0, outputs=0, queries=0;
            bool draft=false;
            for (int j=0; j<gf->n_nodes; ++j) {
                const struct ggml_tensor * t=gf->nodes[j];
                if (!strncmp(t->name,"mtp_eh_proj-",12)) draft=true;
                if (!strcmp(t->name,"result_output")) outputs=(int)t->ne[1];
                if (t->op==GGML_OP_FLASH_ATTN_EXT) queries=MAX(queries,(int)t->ne[2]);
                if (t->op==GGML_OP_MUL_MAT && t->src[0]->ne[0]>=512)
                    width=MAX(width,(int)t->src[1]->ne[1]);
            }
            const int kind=draft ? (queries>=256 ? 1 : queries==1 ? 2 : 0)
                                 : (queries>=256 ? 3 : outputs==queries && queries>=2 && queries<=8 ? 4 : 0);
            const int index=++seen[kind];
            const bool sample=kind && index<=8 && index%2==0;
            const bool audit=false;
            if (sample) fprintf(stderr,"MPPHASE %d %d %d %d %d\n",graph_id,kind,width,outputs,gf->n_nodes);
"""
SPLIT = """
                const char * group=mp_group(gf->nodes[i0]);
                if (sample) {
                    i1=MIN(i0+mp_first_span(gf,i0),gf->n_nodes);
                    while (i1<gf->n_nodes && ggml_op_is_empty(gf->nodes[i1]->op)) ++i1;
                }
"""


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = shared_sources(raw, "q5four")
    if mode == "control":
        return src
    return instrument(src)


def instrument(src):
    c = replace_once(trace(src[CONTEXT]), DETAIL, SPLIT)
    start = c.index("            static int graph_id = 0;")
    src[CONTEXT] = (
        c[:start] + SELECT + c[c.index("            for (int i0 = 0;", start) :]
    )
    decl = "int ggml_metal_fusion_max(const struct ggml_cgraph * gf, int idx);"
    src[HEADER] = replace_once(
        src[HEADER],
        decl,
        decl + "\n" + decl.replace("ggml_metal_fusion_max", "mp_first_span"),
    )
    body = src[TABLE]
    helper = body[body.index("int ggml_metal_fusion_max(") :]
    helper = replace_once(helper, "ggml_metal_fusion_max", "mp_first_span")
    src[TABLE] += "\n" + replace_once(helper, "i_f += len;", "i_f += len; break;")
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
