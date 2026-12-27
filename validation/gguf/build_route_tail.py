"""Keep compact expert routing records in the unused half of the private GLU."""

from .build_fusion_v5 import TABLE
from .build_joint_prompt import patch_sources as compact
from .build_moe import build_variants, replace_once
from .build_prefill import HOST
from .build_prefill_v2 import MATMUL
from .build_short_q6 import HASHES

MODES = ("control", "routetail", "routelate")


def apply(src, mode):
    if mode not in MODES[1:]:
        raise ValueError(mode)
    if "device half * y = (device half *)dst + ulong(offset+r)*args.ne0 + first;" not in src.get(MATMUL, ""):
        raise ValueError("Only the private half-width GLU has room for routing data")
    # compact16 stores each output once as a half, while the graph reserves
    # four bytes per element. The four-op fusion prohibits other GLU readers.
    # Retain all input/output overlap, type, stride and visibility checks.
    table = src[TABLE]
    table = replace_once(
        table,
        "mp_plan_buffer(nodes)<0 || uintptr_t(glu->data)%16",
        """!glu->data || glu->view_src || glu->ne[3]!=1 ||
         glu->type!=GGML_TYPE_F32 || !ggml_is_contiguous(glu) ||
         glu->ne[0]!=w->ne[0] || ggml_nbytes(glu)%32 || uintptr_t(glu->data)%16""",
    )
    host = src[HOST]
    start = host.index("                const int scratch = mp_plan_buffer(nodes);",
                       host.index("ggml_tensor * next_down = nullptr;"))
    end = host.index("                    bid_ids = bid_tpe;", start)
    host = host[:start] + """                const size_t room = ggml_nbytes(nodes[2])/2;
                const size_t desc = ggml_metal_op_mul_mat_id_extra_tpe(op);
                const size_t ids_size = ggml_metal_op_mul_mat_id_extra_ids(op);
                auto scratch = ggml_metal_get_buffer_id(nodes[2]);
                if (desc <= room && ids_size <= room - desc && !(desc%4) &&
                    !(scratch.offs%16) && scratch.offs <= SIZE_MAX - ggml_nbytes(nodes[2])) {
                    bid_tpe = scratch;
                    bid_tpe.offs += room;
""" + host[end:]
    if mode == "routelate":
        # The output can reuse a retired gate activation only after the
        # gate stage has completed. Both down dispatches write disjoint slots.
        # The IDs, weights and compact GLU (including its tail) stay live.
        table = replace_once(table, "mp_overlaps(down, gate->src[1]) ||", "")
        zero = host.index("        // zero the rows that no expert owns", start)
        begin = host.index("        {\n", zero)
        finish = host.index("        // this barrier", begin)
        original = host[begin:finish].rstrip()
        if original.count("ggml_metal_library_get_pipeline_mul_mm_id_zero") != 1:
            raise ValueError("Unexpected zero dispatch")
        host = host[:begin] + "        if (!next_down) " + original.lstrip() + "\n\n" + host[finish:]
        marker = """                if (next_down) {
                    ggml_metal_op_concurrency_reset(ctx);"""
        host = replace_once(host, marker, marker + "\n" + original)
    src[TABLE] = table
    src[HOST] = host
    return src


def patch_sources(raw, mode):
    if mode == "control":
        return compact(raw, "control")
    if mode not in MODES:
        raise ValueError(mode)
    return apply(compact(raw, "compact16"), mode)


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
