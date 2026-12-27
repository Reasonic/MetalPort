"""Exact: the stream chain of a prompt chunk in blocks of tokens that stay in the shared cache.

Every half layer updates four residual streams, normalizes them into a copy of 64 MB per chunk, and reads
that copy twice: for the low-rank projection and for the gated mix. Nothing else reads it.
Here all five steps run for some tokens at a time, and every block reuses the same small part of the copy.
The unused rest of the copy holds the unpacked projection weights and the two small results that only the chain
reads. The kernels are the same, so results are too.
Memory of the inputs may already belong to outputs of the chain. That is allowed only where the output starts at or
before the input and has no longer rows, because rows of the input are then overwritten after their use.
"""
from . import build_t_prompt_more as more
from .build_moe import build_variants, replace_once
from .build_prefill import HOST

HASHES = more.HASHES
SIZES = {"chain256": 256, "chain512": 512, "chain1024": 1024, "chain1536": 1536}
MODES = tuple(m + a for m in SIZES for a in ("", "Audit"))

CODE = r"""
static bool mp_slim_fits(const ggml_tensor * op);
struct mp_chain_t { const ggml_tensor * update, * mul, * mm, * scale, * silu, * up, * mix; };
static bool mp_chain_rows(const ggml_tensor * in, size_t step_in, const ggml_tensor * out, size_t step_out) {
    return mp_apart(in, out) || (step_in >= step_out && (const char *) in->data >= (const char *) out->data);
}
static bool mp_chain_plan(ggml_metal_op_t ctx, int idx) {
    const auto * update = ctx->node(idx);
    if (!ctx->use_fusion() || update->op != GGML_OP_DSV4_HC_POST || update->ne[1] != 4 || update->ne[2] < 1024 || update->ne[2] > 65536 || update->ne[3] != 1 ||
        !ggml_metal_device_get_props(ctx->dev)->has_tensor || idx + 8 >= ctx->n_nodes()) return false;
    int n = 1;
    const auto * fusion = ctx->can_fuse(idx, GGML_METAL_FUSION_FULL, &n);
    if (!fusion || ggml_metal_fusion_get_id(fusion) != GGML_METAL_FUSION_MP_RESIDUAL) return false;
    const auto * mul = ctx->node(idx + 2);
    const int last = std::min(ctx->n_nodes() - 1, idx + 96);
    int m = -1, s = -1, a = -1, u = -1;
    for (int i = idx + 3; i < last && u < 0; ++i) {
        const auto * t = ctx->node(i);
        if (m < 0 && t->op == GGML_OP_MUL_MAT && mp_root(t->src[1]) == mul) m = i;
        else if (m >= 0 && s < 0 && t->src[0] == ctx->node(m)) s = i;
        else if (s >= 0 && a < 0 && mp_is_unary(t, GGML_UNARY_OP_SILU) && t->src[0]->view_src == ctx->node(s)) a = i;
        else if (a >= 0 && t->op == GGML_OP_MUL_MAT && t->src[1] == ctx->node(a)) u = i;
    }
    if (u < 0) { @WHY1@ return false; }
    const auto * mm = ctx->node(m), * scale = ctx->node(s), * silu = ctx->node(a), * up = ctx->node(u), * mix = ctx->node(u + 1);
    const int64_t T = update->ne[2];
    const auto * f = ctx->can_fuse(u, GGML_METAL_FUSION_FULL, &n);
    if (!f || ggml_metal_fusion_get_id(f) != GGML_METAL_FUSION_MP_GATE || n != 2 || mp_root(mix->src[0]) != mul || mix->src[0]->data != mul->data || mm->src[1]->data != mul->data ||
        !mp_slim_fits(mm) || mm->ne[1] != T || !ggml_is_contiguous(mul) || ggml_nelements(mul) != update->ne[0]*4*T) { @WHY2@ return false; }
    if (scale->op != GGML_OP_SCALE || scale->view_src || !mp_plain(scale) || !mp_plain(mm) || !mp_plain(silu) || !mp_plain(mix) || !mp_plain(up) || up->view_src ||
        ggml_get_op_params_f32(scale, 0) != 0.25f || ggml_get_op_params_f32(scale, 1) != 0.0f || !ggml_are_same_shape(scale, mm) || silu->src[0]->view_offs ||
        silu->src[0]->nb[1] != scale->nb[1] || silu->ne[1] != T || silu->ne[0] % 32 || !ctx->mp_private(m, 1) || !ctx->mp_private(a, 1) || !ctx->mp_private(u, 1)) { @WHY3@ return false; }
    const int64_t K = up->src[0]->ne[0], M = up->src[0]->ne[1];
    if (up->src[0]->type != GGML_TYPE_Q6_K || !ggml_is_contiguous(up->src[0]) || K % 256 || M % 128 || mix->ne[1] != T || mix->ne[0] != update->ne[0] || M != 4*mix->ne[0]) { @WHY4@ return false; }
    // Nobody else reads the copy, and nobody reads the other results before the end of the chain.
    const auto part = [&](int i) { return i < idx + 3 || i == m || i == s || i == a || i == u || i == u + 1; };
    for (int i = idx + 3; i < ctx->n_nodes(); ++i) if (!part(i)) {
        for (const auto * t : ctx->node(i)->src) if (t) {
            const auto * r = mp_root(t);
            if (r == mul || (i < u && (r == update || r == mm || r == scale || r == silu))) { @WHY5@ return false; }
        }
    }
    // Inputs of the update stay readable until their block is done.
    const bool open = ctx->mp_has(ctx->mp_late, update->src[2]);
    const auto * z = open ? update->src[2]->src[0]->src[0] : update->src[2];
    const ggml_tensor * in[3] = {update->src[0], update->src[1], z};
    const size_t step_in[3] = {update->src[0]->nb[1], update->src[1]->nb[2], z->nb[1]};
    if (!mp_plain(in[0]) || !mp_plain(in[1]) || in[0]->ne[1] != T || in[1]->ne[2] != T || z->ne[0] != 4 || z->ne[1] != T) { @WHY6@ return false; }
    for (int i = idx + 3; i < u; ++i) if (!part(i)) for (const auto * t : in) if (!mp_apart(ctx->node(i), t)) { @WHY7@ return false; }
    const ggml_tensor * out[3] = {update, scale, mix};
    const size_t step_out[3] = {update->nb[2], scale->nb[1], mix->nb[1]};
    for (int i = 0; i < 3; ++i) {
        if (!mp_apart(in[i], mul)) { @WHY8@ return false; }
        // The update reads and writes in one kernel: fully apart, or each row exactly in place.
        if (!mp_apart(in[i], update) && !(in[i]->data == update->data && step_in[i] == step_out[0])) { @WHY12@ return false; }
        for (int o = 1; o < 3; ++o) if (!mp_chain_rows(in[i], step_in[i], out[o], step_out[o])) { @WHY9@ return false; }
    }
    for (int o = 0; o < 3; ++o) {
        if (!mp_apart(out[o], mul)) { @WHY10@ return false; }
        for (int q = 0; q < o; ++q) if (!mp_apart(out[o], out[q])) { @WHY11@ return false; }
    }
    for (const char * name : {"kernel_mp_slim_expand", "kernel_mp_slim_tile_staged", "kernel_mp_slim_tail_staged", "kernel_mp_short_mix", "kernel_mp_stage_gate_expand", "kernel_mp_stage_gate", "kernel_mp_residual_norm", "kernel_mp_residual_open"}) {
        auto p = mp_late_pipeline(ctx, name);
        if (!p.pipeline || ggml_metal_pipeline_max_theads_per_threadgroup(p) < (std::strstr(name, "residual") ? int(update->ne[0]/4) : 128)) { @WHY13@ return false; }
    }
    const size_t need = size_t(@BLOCK@)*(4*update->nb[1] + mm->nb[1] + silu->nb[1]) + 64 + size_t(mm->src[0]->ne[1] + 64)*mm->src[0]->ne[0]*2 + size_t(K)*M*2;
    if (ggml_nbytes(mul) < need || mm->src[0]->ne[1] % 64 == 0 || mm->src[0]->ne[1] % 64 > 8) { @WHY14@ return false; }
    for (int i : {idx, idx + 1, idx + 2, m, s, a}) ctx->mp_late.push_back(ctx->node(i));
    ctx->mp_chains.push_back({update, mul, mm, scale, silu, up, mix});
    return true;
}
static int mp_chain_run(ggml_metal_op_t ctx, const ggml_tensor * node) {
    if (ctx->mp_chains.empty() || ctx->mp_chains.back().up != node) return 0;
    const auto c = ctx->mp_chains.back();
    ctx->mp_chains.pop_back();
    const auto * norm = c.mul->src[0], * weight = c.mul->src[1], * w = c.mm->src[0];
    const bool open = ctx->mp_has(ctx->mp_late, c.update->src[2]);
    const auto * sig = open ? c.update->src[2]->src[0] : nullptr;
    const auto * z = open ? sig->src[0] : c.update->src[2];
    mp_late_wait(ctx, {c.update, norm, c.mul, c.mm, c.scale, c.silu, c.up, c.mix});
    if (open) mp_late_wait(ctx, {sig, c.update->src[2]});
    auto enc = ctx->enc;
    const auto at = [](const ggml_tensor * t, size_t offs) { auto id = ggml_metal_get_buffer_id(t); id.offs += offs; return id; };
    const int T = int(c.update->ne[2]), block = @BLOCK@;
    const size_t wide = GGML_PAD(size_t(block)*4*c.update->nb[1], 16);
    struct { int K, M, N, base; } args = {int(w->ne[0]), int(w->ne[1]), 0, 0};
    const size_t gate = GGML_PAD(wide + size_t(args.M + 8 - args.M % 64)*args.K*2, 16);
    const size_t raw = GGML_PAD(gate + size_t(c.up->src[0]->ne[0])*c.up->src[0]->ne[1]*2, 16), active = GGML_PAD(raw + size_t(block)*c.mm->nb[1], 16);
    ggml_metal_encoder_set_pipeline(enc, mp_late_pipeline(ctx, "kernel_mp_slim_expand"));
    ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer(enc, at(w, 0), 1);
    ggml_metal_encoder_set_buffer(enc, at(c.mul, wide), 2);
    ggml_metal_encoder_dispatch_threadgroups(enc, int(int64_t(args.K)*args.M/512), 1, 1, 32, 1, 1);
    const auto * v = c.up->src[0];
    ggml_metal_encoder_set_pipeline(enc, mp_late_pipeline(ctx, "kernel_mp_stage_gate_expand"));
    ggml_metal_encoder_set_buffer(enc, at(v, 0), 1);
    ggml_metal_encoder_set_buffer(enc, at(c.mul, gate), 2);
    ggml_metal_encoder_dispatch_threadgroups(enc, int(v->ne[0]*v->ne[1]/2048), 1, 1, 128, 1, 1);
    float eps = ggml_get_op_params_f32(norm, 0), factor = ggml_get_op_params_f32(c.mix, 0);
    uint32_t weight_rows = weight->ne[1], streams = 4;
    int step = int(z->nb[1]/4);
    for (int t = 0; t < T; t += block) {
        const int n = std::min(block, T - t);
        // The first block does not need the unpacked weights yet, so it runs beside the unpacking.
        ggml_metal_encoder_set_pipeline(enc, mp_late_pipeline(ctx, open ? "kernel_mp_residual_open" : "kernel_mp_residual_norm"));
        ggml_metal_encoder_set_bytes(enc, &eps, sizeof(eps), 0);
        ggml_metal_encoder_set_buffer(enc, at(c.update->src[0], t*c.update->src[0]->nb[1]), 1);
        ggml_metal_encoder_set_buffer(enc, at(c.update->src[1], t*c.update->src[1]->nb[2]), 2);
        ggml_metal_encoder_set_buffer(enc, at(z, t*z->nb[1]), 3);
        ggml_metal_encoder_set_buffer(enc, at(weight, 0), 4);
        ggml_metal_encoder_set_buffer(enc, at(c.update, t*c.update->nb[2]), 5);
        ggml_metal_encoder_set_buffer(enc, at(c.mul, 0), 6);
        ggml_metal_encoder_set_bytes(enc, &weight_rows, sizeof(weight_rows), 7);
        ggml_metal_encoder_set_bytes(enc, &streams, sizeof(streams), 8);
        if (open) ggml_metal_encoder_set_bytes(enc, &step, sizeof(step), 9);
        ggml_metal_encoder_dispatch_threadgroups(enc, 4*n, 1, 1, int(c.update->ne[0]/4), 1, 1);
        ggml_metal_encoder_memory_barrier(enc);
        args.N = n;
        for (int part = 0; part < 2; ++part) {
            args.base = part ? args.M/64*64 : 0;
            ggml_metal_encoder_set_pipeline(enc, mp_late_pipeline(ctx, part ? "kernel_mp_slim_tail_staged" : "kernel_mp_slim_tile_staged"));
            ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
            ggml_metal_encoder_set_buffer(enc, at(w, 0), 1);
            ggml_metal_encoder_set_buffer(enc, at(c.mul, 0), 2);
            ggml_metal_encoder_set_buffer(enc, at(c.mul, raw), 3);
            ggml_metal_encoder_set_buffer(enc, at(c.mul, wide), 4);
            ggml_metal_encoder_set_threadgroup_memory_size(enc, 4096, 0);
            if (part) ggml_metal_encoder_dispatch_threadgroups(enc, (n + 31)/32, 1, 1, 32, 1, 1);
            else ggml_metal_encoder_dispatch_threadgroups(enc, (n + 63)/64, args.M/64, 1, 128, 1, 1);
        }
        ggml_metal_encoder_memory_barrier(enc);
        int mixing[4] = {int(c.scale->ne[0]), int(c.silu->ne[0]), n, 0};
        ggml_metal_encoder_set_pipeline(enc, mp_late_pipeline(ctx, "kernel_mp_short_mix"));
        ggml_metal_encoder_set_bytes(enc, mixing, sizeof(mixing), 0);
        ggml_metal_encoder_set_buffer(enc, at(c.mul, raw), 1);
        ggml_metal_encoder_set_buffer(enc, at(c.scale, t*c.scale->nb[1]), 2);
        ggml_metal_encoder_set_buffer(enc, at(c.mul, active), 3);
        ggml_metal_encoder_dispatch_threadgroups(enc, (mixing[0] + 31)/32, n, 1, 32, 1, 1);
        ggml_metal_encoder_memory_barrier(enc);
        int dims[4] = {int(v->ne[0]), int(c.mix->ne[0]), n, 4};
        ggml_metal_encoder_set_pipeline(enc, mp_late_pipeline(ctx, "kernel_mp_stage_gate"));
        ggml_metal_encoder_set_bytes(enc, dims, sizeof(dims), 0);
        ggml_metal_encoder_set_buffer(enc, at(c.mul, gate), 1);
        ggml_metal_encoder_set_buffer(enc, at(c.mul, active), 2);
        ggml_metal_encoder_set_buffer(enc, at(c.mul, 0), 3);
        ggml_metal_encoder_set_buffer(enc, at(c.mix, t*c.mix->nb[1]), 4);
        ggml_metal_encoder_set_bytes(enc, &factor, sizeof(factor), 5);
        ggml_metal_encoder_set_threadgroup_memory_size(enc, 16384, 0);
        ggml_metal_encoder_dispatch_threadgroups(enc, (n + 31)/32, dims[1]/128, 1, 128, 1, 1);
        if (t + n < T) ggml_metal_encoder_memory_barrier(enc);
    }
    mp_late_done(ctx, {c.update, norm, c.mul, c.mm, c.scale, c.silu, c.up, c.mix});
    if (open) mp_late_done(ctx, {sig, c.update->src[2]});
    @TRACE@
    return 2;
}
"""


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    audit, name = mode.endswith("Audit"), mode.removesuffix("Audit")
    src = more.patch_sources(raw, "moreAll" + ("Audit" if audit else ""))
    code = CODE.replace("@BLOCK@", str(SIZES[name])).replace("@TRACE@", r'std::fprintf(stderr, "MPTRACE CHAIN %d open %d\n", T, int(open));' if audit else "")
    for i in range(14, 0, -1):
        code = code.replace(f"@WHY{i}@", rf'std::fprintf(stderr, "MPTRACE CHAIN no {i}\n");' if audit else "")
    host = src[HOST]
    mark = "static int ggml_metal_op_encode_impl(ggml_metal_op_t ctx, int idx) {"
    host = replace_once(host, mark, code + mark)
    host = replace_once(host, "    std::vector<const ggml_tensor *> mp_late; ", "    struct mp_chain { const ggml_tensor * update, * mul, * mm, * scale, * silu, * up, * mix; };\n    std::vector<mp_chain> mp_chains;\n    std::vector<const ggml_tensor *> mp_late; ")
    host = replace_once(host, "struct mp_chain_t { const ggml_tensor * update, * mul, * mm, * scale, * silu, * up, * mix; };\n", "")
    mark = "    if (!ctx->mp_has(ctx->mp_late, node) && (mp_more_mix_plan("
    host = replace_once(host, mark, "    if (mp_chain_plan(ctx, idx)) return 1;\n    if (const int done = mp_chain_run(ctx, node)) return done;\n" + mark)
    src[HOST] = host
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
