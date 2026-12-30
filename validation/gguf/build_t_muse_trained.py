"""Muse Glimmer with the input rounding that its INT4 file was trained with. NOT bit-exact, fast mode only.

Meta's recipe for the file: weights of 4 bits with one scale and offset for 256 values, inputs as INT8 with one scale per token.
Both builds round inputs like that and differ in the weights. They are on top of fastTileChain:

  museToken   museWideWalk with one input scale per token instead of one for every 256 columns. Weights keep their exact
              values, so this is the recipe itself.
  museFlat    the flat kernels of build_t_muse_flat without its list of large inputs. Weights are rounded once more, to one
              INT8 scale per row, which is not part of the recipe.

  museFlat256, museFlat512, museFlat3328   museFlat with an input scale and a weight scale for every so many columns.
              Finer than the recipe. Where a row cannot be cut like that, the parts are smaller.
  museMix     museFlat for the products that make a row at least twice as long (gate and up), museWideWalk for all others.
              On recorded inputs one scale per token is far more harmful for down than for gate and up.

Comparing the first two on whole answers tells which rounding costs what. museFlat1 has the arithmetic of museFlat, but it still
looks for large inputs, so its speed is not that of the flat kernels.
Result on an M5, 29 December 2026: one input scale per token costs 1.1 to 1.6% perplexity, whether the weights are rounded or not.
museMix stays below 0.6% including two standard errors and reads 2,048 tokens at 277 tokens/s, exact mode at 197. museFlat512 is
no faster than exact mode, museFlat3328 misses the limit on one text. See docs/SPLASH_MUSE.md.
"Audit" at the end adds one MPTRACE MUSE line for each product that uses the new path.
"""
from . import build_t_muse as muse
from . import build_t_muse_flat as flat
from .build_moe import build_variants, replace_once
from .build_prefill import HOST
from .build_prefill_v2 import MATMUL

WIDTH = {"museFlat": 0, "museFlat256": 1, "museFlat512": 2, "museFlat3328": 13}      # blocks of 256 columns that share a scale, 0 is all
BASES = "museToken", *WIDTH, "museMix"
MODES = tuple(name + end for end in ("", "Audit") for name in BASES)
HASHES = muse.HASHES

LOOP = "    for (int b = 0; b < blocks; ++b, x += 256, out += 128) {\n"
WHOLE = """    // One scale for the whole token.
    float2 most = 0;
    for (int g = 0; g < 4*blocks; ++g) most = max(most, abs(float2(x[64*g + lane], x[64*g + 32 + lane])));
    const float whole = simd_max(max(most.x, most.y));
"""
LIMIT = "const float limit = simd_max(max(top.x, top.y));"

# The number of parts is an argument here, because rows of different lengths need different numbers.
SHADER = (flat.KERNELS.replace("template<int PARTS>\n", "").replace("@INSTANCES@\n", "#undef PARTS\n")
          .replace("#ifdef GGML_METAL_HAS_TENSOR\n", "#ifdef GGML_METAL_HAS_TENSOR\n#define PARTS (a.unused)\n"))

PLAN = """struct mp_muse_plan { size_t inputs, steps, scales, total; };
static int mp_muse_parts(const ggml_tensor * w) {
    const int blocks = w->ne[0]/256;
    int a = blocks, b = @WIDTH@;       // the largest width that divides both
    while (b) { const int c = a%b; a = b; b = c; }
    return blocks/a;
}
"""
AREAS = """    plan.steps = plan.inputs + GGML_PAD(size_t(ggml_nelements(x)), 256);
    plan.scales = plan.steps + GGML_PAD(size_t(x->ne[1])*mp_muse_parts(w)*sizeof(float), 256);
    plan.total = plan.scales + size_t(w->ne[1])*mp_muse_parts(w)*sizeof(float);
"""


def cut(text, start, end):
    """text without the part from start up to end, which must both be there once."""
    if text.count(start) != 1 or text.count(end) < 1:
        raise ValueError(start)
    first = text.index(start)
    return text[:first] + text[text.index(end, first):]


def host_code(audit, width=0):
    """The host side of museFlat8 without the list."""
    code = replace_once(muse.HOST_CODE, "struct mp_muse_plan { size_t inputs, steps, total; };\n", PLAN)
    first, last = code.index("    plan.steps = "), code.index("    return true;\n}\nstatic size_t mp_muse_extra")
    encode = replace_once(flat.ENCODE, "kernel_mp_spike_inputs", "kernel_mp_flat_inputs")
    encode = replace_once(encode, "kernel_mp_spike_matmul", "kernel_mp_flat_matmul")
    encode = replace_once(encode, '\n         list = mp_late_pipeline(ctx, "kernel_mp_spike_list"), matmul', "\n         matmul")
    encode = replace_once(encode, " || !list.pipeline", "")
    encode = replace_once(encode, "kernel_mp_flat_rows_1", "kernel_mp_flat_rows")
    encode = cut(encode, "    start(list, ", "    start(matmul, ")
    encode = replace_once(encode, ", at(plan.starts), at(plan.list)});", "});")
    encode = replace_once(encode, "@LIMIT@", "mp_muse_parts(op->src[0])")
    code = code[:first] + AREAS + code[last:code.index("static bool mp_muse_encode(")] + encode
    code = replace_once(code, "@WIDTH@", str(width))
    return code.replace("@TRACE@", r'std::fprintf(stderr, "MPTRACE MUSE %d %d %d\n", dims[0], dims[1], dims[2]);' if audit else "")


def mix(raw, audit):
    """Both paths in one library. The flat one has names of its own and asks first."""
    src = muse.walk_wide(muse.patch_sources(raw, "museWide" + "Audit"*audit))
    src[MATMUL] += SHADER
    code = replace_once(host_code(audit), "        w->ne[0] < 1024 ||", "        w->ne[1] < 2*w->ne[0] || w->ne[0] < 1024 ||")
    code = code.replace("mp_muse_", "mp_flat_").replace("MPTRACE MUSE", "MPTRACE MUSE FLAT")
    host = replace_once(src[HOST], muse.EXTRA_HEAD, code + muse.EXTRA_HEAD)
    host = replace_once(host, " : mp_muse_extra(op);", " : std::max(mp_muse_extra(op), mp_flat_extra(op));")
    host = replace_once(host, "    if (mp_muse_encode(ctx, op)) return 1;\n", "    if (mp_flat_encode(ctx, op) || mp_muse_encode(ctx, op)) return 1;\n")
    src[HOST] = "#include <algorithm>\n#include <initializer_list>\n" + host
    return src


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    audit = mode.endswith("Audit")
    if mode.startswith("museMix"):
        return mix(raw, audit)
    if mode.startswith("museToken"):
        src = muse.patch_sources(raw, "museWide" + "Audit"*audit)
        src = muse.walk_wide(src)
        src[MATMUL] = replace_once(replace_once(src[MATMUL], LOOP, WHOLE + LOOP), LIMIT, "const float limit = whole;")
        return src
    src = muse.repair(muse.release.patch_sources(raw, "fastTileChain"))
    src[MATMUL] += SHADER
    host = replace_once(src[HOST], muse.EXTRA_HEAD, host_code(audit, WIDTH[mode.removesuffix("Audit")]) + muse.EXTRA_HEAD)
    host = replace_once(host, muse.EXTRA_BODY, muse.EXTRA_BODY.replace(" : 0;", " : mp_muse_extra(op);"))
    host = replace_once(host, muse.CALL, "    if (mp_muse_encode(ctx, op)) return 1;\n" + muse.CALL)
    src[HOST] = "#include <atomic>\n#include <initializer_list>\n#include <map>\n#include <mutex>\n#include <thread>\n#include <vector>\n" + host
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
