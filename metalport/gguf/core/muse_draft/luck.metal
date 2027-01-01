// For answers that are not greedy. The target's choice at a place is the token with the best score over the temperature plus noise, and the noise depends only on the
// seed, the place and the token. So the draft can know it: it adds the same noise to its own scores, and its tree guesses the token that will win, not the likeliest one.
// What top_k, top_p and min_p cut away is not looked at here.
#include "round_numbers.metalh"

struct Luck { uint cold, seed0, seed1; };       // as in Wish
// Groups: places, one SIMD group. A lane has a candidate, and its noise is the same behind every candidate before
kernel void draft_luck(constant Check & next [[buffer(0)]], device const int * ids [[buffer(1)]], device float * pairs [[buffer(2)]], constant Luck & a [[buffer(30)]], uint place [[threadgroup_position_in_grid]], uint b [[thread_index_in_simdgroup]]) {
    if (place == 0 || b >= 16) return;
    const float noise = float(round_luck(0, uint(ids[place*16 + b]), next.first + place, a.seed0, a.seed1))/float(ROUND_ONE), cold = float(a.cold)/65536;
    for (uint before = 0; before < 16; ++before) { device float & s = pairs[(place*16 + before)*16 + b]; s = s*cold + noise; }
}
