// Preserve the scalar greedy selector's first maximum and invalid-score rules.
// Four independent streams shorten the read dependency on long score rows.
static int mp_select_scores(const float * scores, int count) {
    float best = -INFINITY;
    int index = -1;
    int i = 0;
#ifdef __aarch64__
    // Alternative FP handling and input flushing can change ties and NaNs.
    // Preserve the worker's scalar behavior there. Never change thread state.
    unsigned long long fpcr;
    __asm__ volatile("mrs %0, fpcr" : "=r"(fpcr));
    const int limit = (fpcr & ((1ull << 24) | 3ull)) ? 0 : count;
    int block = -1;
    for (; i <= limit - 256; i += 256) {
        float32x4_t a = vdupq_n_f32(best), b = a, c = a, d = a;
        for (int j = i; j < i + 256; j += 16) {
            a = vmaxq_f32(a, vld1q_f32(scores + j));
            b = vmaxq_f32(b, vld1q_f32(scores + j + 4));
            c = vmaxq_f32(c, vld1q_f32(scores + j + 8));
            d = vmaxq_f32(d, vld1q_f32(scores + j + 12));
        }
        // FMAX, not FMAXNM, propagates a NaN in any lane.
        float top = vmaxvq_f32(vmaxq_f32(vmaxq_f32(a,b), vmaxq_f32(c,d)));
        if (std::isnan(top)) throw std::runtime_error("invalid score");
        if (top > best) {
            best = top;
            block = i;
        }
    }
    if (block >= 0) {
        for (int j = block; j < block + 256; ++j) {
            if (scores[j] == best) { index = j; break; }
        }
    }
#endif
    for (; i < count; ++i) {
        if (std::isnan(scores[i])) throw std::runtime_error("invalid score");
        if (scores[i] > best) { best = scores[i]; index = i; }
    }
    if (index < 0 || !std::isfinite(best)) throw std::runtime_error("no valid token");
    return index;
}
