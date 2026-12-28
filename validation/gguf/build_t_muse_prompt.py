"""Faster Q4_K products of long prompts on the matrix unit, with stock's score bits. For the exact and the fast build.

pair_walk() is musePairWalk of build_t_muse, limited to what was tested: float inputs, rows of 1,024 to 19,968 weights,
at least 512 weight rows and 512 tokens. The code is part of the matrix-unit kernel, so other chips never run it.
  pair   64 columns for each multiply instead of 32
  walk   neighbouring threadgroups share the tokens instead of the weight rows
Neither works alone: pairs without the walk were 42% slower than stock with 19,968 columns. So both have the same limits.

Tested on one M5 with 10 cores and macOS 26: on made-up blocks no output bit differed from stock, and with Muse Glimmer Q4_K
the score digests equalled stock's after prompts of 1, 33, 500, 2,048 and 4,101 tokens. The blocks were tested in 11 shapes of
Muse and Qwen3.5 with 512, 600 and 2,048 tokens.

macOS compiles the kernels, and another version may add in another order. So the path is on by itself only with macOS 26, where
the bits were compared. MP_PAIR_WALK=1 or 0 decides on any version. One function decides for the shader (a macro) and for the
host. Without the macro the shader is stock's again.
"""
from . import build_t_muse as muse
from .build_moe import build_variants, replace_once
from .build_prefill import HOST
from .build_prefill_v2 import MATMUL

COLUMNS = 1024, 19968
ROWS = TOKENS = 512
OBJC = "ggml-metal-device.m"
MODES = ("museLong",)
HASHES = muse.HASHES
SHADER = f"MP_PAIR_WALK_ON && K >= {COLUMNS[0]} && K <= {COLUMNS[1]} && M >= {ROWS} && N >= {TOKENS}"
HOST_LIMITS = f"mp_pair_walk_on() && ne00 >= {COLUMNS[0]} && ne00 <= {COLUMNS[1]} && ne01 >= {ROWS} && ne11 >= {TOKENS}"

TENSOR_MACRO = '        [prep setObject:@"1" forKey:@"GGML_METAL_HAS_TENSOR"];\n'
OBJC_HEAD = '#include <Metal/Metal.h>\n'
DECIDE = """
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

// Long Q4_K products in another order of tiles and columns. Equal score bits were shown with macOS 26 only.
bool mp_pair_walk_on(void) {
    static int on = -1;         // the same answer for the whole process: 1 or 0
    if (on < 0) {
        const char * text = getenv("MP_PAIR_WALK");
        char version[32] = {0};
        size_t size = sizeof(version) - 1;
        on = text && *text ? !strcmp(text, "1") : sysctlbyname("kern.osproductversion", version, &size, NULL, 0) == 0 && !strncmp(version, "26.", 3);
    }
    return on;
}
"""
SHADER_HEAD = """#if defined(MP_PAIR_WALK)
#define MP_PAIR_WALK_ON true
#else
#define MP_PAIR_WALK_ON false
#endif
"""


def pair_walk(src):
    """Works on any source set that build_t_exact_prompt or build_t_decode_release made, and changes it."""
    pair = replace_once(muse.PAIR, "K >= 512 && K <= @LIMIT@ && M >= 128 && N >= 256", SHADER)
    src[MATMUL] = SHADER_HEAD + replace_once(src[MATMUL], muse.PAIR_HEAD, pair + muse.PAIR_HEAD)
    src[OBJC] = replace_once(src[OBJC], OBJC_HEAD, OBJC_HEAD + DECIDE)
    src[OBJC] = replace_once(src[OBJC], TENSOR_MACRO, TENSOR_MACRO + '        if (mp_pair_walk_on()) [prep setObject:@"1" forKey:@"MP_PAIR_WALK"];\n')
    # The host gives both kernels the same threadgroup memory. Its rule and the one in the shader must be the same.
    src[HOST] = replace_once(src[HOST], muse.PAIR_HOST, muse.PAIR_HOST.replace("op->src[0]->type == GGML_TYPE_Q5_K",
                             f"(op->src[0]->type == GGML_TYPE_Q5_K || (op->src[0]->type == GGML_TYPE_Q4_K && {HOST_LIMITS}))"))
    src[HOST] = 'extern "C" bool mp_pair_walk_on(void);\n' + src[HOST]
    src[MATMUL] = replace_once(src[MATMUL], muse.WALK, muse.WALK.replace("(is_same<block_q, block_q5_K>",
                               f"((is_same<block_q, block_q4_K>::value && MP_PAIR_WALK_ON && K <= {COLUMNS[1]}) || is_same<block_q, block_q5_K>"))
    return src


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    return pair_walk(muse.patch_sources(raw, "museExact"))


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
