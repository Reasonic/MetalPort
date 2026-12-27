// Pick the highest score with vector instructions. Same choice as the plain scan:
// the first maximum wins, any NaN or an infinite maximum is an error.
#pragma once
#include <cmath>
#include <stdexcept>
#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

inline float mp_top_score(const float * s, int n) {
    int i = 0;
    float top = -INFINITY;
#if defined(__ARM_NEON)
    // vmaxq keeps a NaN from either side.
    float32x4_t m[4] = {vdupq_n_f32(top), vdupq_n_f32(top), vdupq_n_f32(top), vdupq_n_f32(top)};
    for (; i + 16 <= n; i += 16)
        for (int k = 0; k < 4; ++k) m[k] = vmaxq_f32(m[k], vld1q_f32(s + i + 4*k));
    top = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m[0], m[1]), vmaxq_f32(m[2], m[3])));
#endif
    for (; i < n; ++i) if (s[i] > top || std::isnan(s[i])) top = std::isnan(top) ? top : s[i];
    if (std::isnan(top)) throw std::runtime_error("invalid score");
    if (!std::isfinite(top)) throw std::runtime_error("no valid token");
    return top;
}

// Calls use(index) for every score above the limit, in order.
template<typename F> inline void mp_scores_above(const float * s, int n, float limit, F use) {
    int i = 0;
#if defined(__ARM_NEON)
    const float32x4_t low = vdupq_n_f32(limit);
    for (; i + 16 <= n; i += 16) {
        const uint32x4_t hit = vorrq_u32(
            vorrq_u32(vcgeq_f32(vld1q_f32(s + i), low), vcgeq_f32(vld1q_f32(s + i + 4), low)),
            vorrq_u32(vcgeq_f32(vld1q_f32(s + i + 8), low), vcgeq_f32(vld1q_f32(s + i + 12), low)));
        if (!vmaxvq_u32(hit)) continue;
        for (int k = i; k < i + 16; ++k) if (s[k] >= limit) use(k);
    }
#endif
    for (; i < n; ++i) if (s[i] >= limit) use(i);
}

inline int mp_pick(const float * s, int n) {
    const float top = mp_top_score(s, n);
    int best = -1;
    mp_scores_above(s, n, top, [&](int i) { if (best < 0) best = i; });
    return best;
}

// Also returns the softmax chance of the choice. Scores 20 below the maximum are ignored.
inline int mp_pick(const float * s, int n, float & chance) {
    const float top = mp_top_score(s, n);
    int best = -1;
    double sum = 0;
    mp_scores_above(s, n, top - 20.f, [&](int i) {
        if (best < 0 && s[i] == top) best = i;
        if (s[i] - top > -20.f) sum += std::exp(s[i] - top);
    });
    chance = float(1.0 / sum);
    return best;
}
