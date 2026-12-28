"""Faster draft checks of 9 to 16 rows on chips without the matrix unit, with stock's score bits.

  stockRows   stock and the rule below
  museRows    museExact and the rule below

Stock multiplies 9 to 16 rows with 32 weight rows by 16 token rows per threadgroup. On an M2 that pipeline allows only 384
threads for the types below and runs at about half speed. 16 weight rows avoid that. Single products with 16 rows, best of
6 on an M2 with macOS 15.7, no bit differed from stock:
  IQ2_XXS  6656 x 19968    4.14 -> 2.32 ms
  Q5_K     6656 x 19968    5.37 -> 2.70 ms
  Q6_K     4096 x 151936  14.80 -> 11.46 ms
  Q8_0     4096 x 12288    0.92 -> 0.80 ms
For Q5_K stock's kernel with 16 weight rows adds the inputs of a block in another order than the one with 32, because the
compiler is free to choose. The kernel here fixes the order of the one it replaces. That order was found by testing all 15.
Another compiler may choose another one, so the whole rule is off on a macOS version other than 15 until t_muse_rows has
shown equal bits there.
t_muse_rows.mm times the tiles and compares their bits. t_muse_rows_engine.cpp does it for a whole model.
"""
from . import build_t_muse as muse
from .build_moe import build_variants, replace_once

DEVICE = "ggml-metal-device.cpp"
KERNELS = "kernels/mul_mv_mma.metal"
HASHES = {**muse.HASHES, KERNELS: "e3add622cd1a881e810d4abce1397e16c1333519ab5856ccd85280417fc42e9a"}
AUTO = "    ggml_metal_mma_tiling tiling = ggml_metal_op_mul_mat_mma_tiling(op);\n"
FUNCTION = "ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mv_mma_auto("
BASE = '''    snprintf(base, 256, "kernel_mul_mv_mma_%s_%s_nt%d_rt%d", ggml_type_name(tsrc0), ggml_type_name(tsrc1), nt, rt);
'''
CODE = r"""// 9 to 16 rows: a pipeline that allows fewer than 512 threads keeps so many values per thread that it runs at about half
// speed. 16 instead of 32 weight rows per threadgroup avoid that. The split of the columns over the SIMD groups stays.
// Only types whose score bits were equal to stock's. On for M2 (Apple family 8) with macOS 15, where that was measured:
// macOS compiles the kernels, and another version may add in another order. MP_ROWS16=1 or 0 decides on any Mac.
static bool mp_rows_known() {
    char version[32] = {};
    size_t size = sizeof(version) - 1;
    return sysctlbyname("kern.osproductversion", version, &size, nullptr, 0) == 0 && std::strncmp(version, "15.", 3) == 0;
}
static bool mp_rows_on(ggml_metal_library_t lib, const ggml_tensor * op) {
    static const char * text = std::getenv("MP_ROWS16");
    static const bool known = mp_rows_known();
    const auto * props = ggml_metal_device_get_props(ggml_metal_library_get_device(lib));
    const ggml_type type = op->src[0]->type;
    return (text ? std::strcmp(text, "1") == 0 : known && !props->has_tensor && props->gpu_family == 8) && op->src[1]->type == GGML_TYPE_F32 &&
        (type == GGML_TYPE_IQ2_XXS || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K || type == GGML_TYPE_Q8_0);
}
static void mp_rows_tiles(ggml_metal_library_t lib, const ggml_tensor * op, bool add, ggml_metal_mma_tiling & tiling) {
    if (tiling.rt != 2 || tiling.nt != 4 || !mp_rows_on(lib, op)) return;
    const int threads = ggml_metal_pipeline_max_theads_per_threadgroup(ggml_metal_library_get_pipeline_mul_mv_mma(lib, op, tiling.nsg, 4, 2, add));
    if (threads < 512 && threads >= tiling.nsg*32) tiling.nt = 2;       // below nsg*32 stock splits the columns in another way
}

"""
OWN = '''    if (tsrc0 == GGML_TYPE_Q5_K && nt == 2 && rt == 2 && mp_rows_on(lib, op) && ggml_metal_op_mul_mat_mma_tiling(op).nt == 4) {
        snprintf(base, 256, "kernel_mp_rows_q5_K_f32_nt2_rt2");
    }
'''
HEAD = "template<short NT, short RT>\nkernel void kernel_mul_mv_mma_q5_K_f32("
ADD = "float u = xs[rt][e][h][0].x + xs[rt][e][h][0].y + xs[rt][e][h][1].x + xs[rt][e][h][1].y;"
ORDERED = """// The order in which stock's kernel with 32 weight rows adds them. Without the pragma the compiler may choose another one.
inline float mp_rows_sum(float a, float b, float c, float d) {
#pragma METAL fp math_mode(safe)
    return ((c + d) + a) + b;
}
"""
INSTANCE = 'template [[host_name("kernel_mp_rows_q5_K_f32_nt2_rt2")]] kernel mul_mv_mma_t kernel_mp_rows_q5_K_f32<2, 2>;\n'


def kernel(text):
    """The Q5_K kernel of the pinned source with a fixed order of additions."""
    start = text.index(HEAD)
    body = text[start:text.index("\n}\n", start) + 3]
    body = replace_once(body, ADD, "float u = mp_rows_sum(xs[rt][e][h][0].x, xs[rt][e][h][0].y, xs[rt][e][h][1].x, xs[rt][e][h][1].y);")
    return ORDERED + replace_once(body, "kernel_mul_mv_mma_q5_K_f32", "kernel_mp_rows_q5_K_f32") + INSTANCE


def rows16(src):
    """Works on any source set that has the two files, and returns a new one."""
    device = replace_once(src[DEVICE], FUNCTION, CODE + FUNCTION)
    device = replace_once(device, AUTO, AUTO + "    mp_rows_tiles(lib, op, add, tiling);\n")
    device = replace_once(device, BASE, BASE + OWN)
    return {**src, DEVICE: "#include <cstdlib>\n#include <cstring>\n#include <sys/sysctl.h>\n" + device, KERNELS: src[KERNELS] + "\n" + kernel(src[KERNELS])}


MODES = ("stockRows", "museRows")


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    return rows16(raw if mode == "stockRows" else {**raw, **muse.patch_sources(raw, "museExact")})


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
