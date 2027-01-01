// The mix's steps, for the mix itself and for the last one in front of the output table.
#pragma once
#include "../qwen4.h"

namespace qwen4 {
struct Mix {
    enum Kind { DOTS, TILES, UNIT };                // mix.metal, mix_tiles.metal, mix_unit.metal
    static std::vector<std::string> kernels(Kind kind);
    static bool fits(Kind kind, const core::Chip & c, const core::Tensor & down, const core::Tensor & up);
    core::Span norm, down, up;                      // the weights
    bool amounts = true;                            // the first product also has the weights of the coming block's output
    void steps(Kind kind, core::Encoder & e, const Places & p, int rows) const;
};
}
