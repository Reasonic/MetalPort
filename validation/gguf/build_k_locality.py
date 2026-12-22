"""Schedule nearby Q5_K and Q6_K verifier columns without changing dot products."""

from .build_decode_rows import DEVICE, HASHES, MV
from .build_moe import build_variants, replace_once
from .build_shared_mv import patch_sources as shared

MODES = ("q8pair", "stripe1", "stripe16", "stripe128", "twice")


def remap(x, y, groups, width, tile):
    """Host reference for the permutation, including the fallback."""
    if width not in (2, 4, 8) or groups % (width * tile):
        return x, y
    return y * (groups // width) + x // (
        width * tile
    ) * tile + x % tile, x // tile % width


def schedule(src, mode, types=("q5_K", "q6_K")):
    if mode not in MODES or not types or not set(types) <= {"q5_K", "q6_K"}:
        raise ValueError("Unsupported schedule")
    if mode == "q8pair":
        return src
    tile = 1 if mode == "twice" else int(mode.removeprefix("stripe"))
    for dtype in types:
        name = f"kernel_mul_mv_{dtype}_f32"
        shader = src[MV]
        a = shader.index(f'[[host_name("{name}")]]')
        b = shader.index("\n}", a) + 2
        original = shader[a:b]
        wrapper = original.replace(name + '"', name + '_local"').replace(
            name + "(", name + "_local("
        )
        i = wrapper.index("    " + name + "_impl")
        call = wrapper[i:-2]
        if mode == "twice":
            extra = "    tgpig.y *= 2;\n" + call + "\n    tgpig.y++;\n" + call
        else:
            extra = (
                f"""    const uint gx = args.ne01 / (N_R0_{dtype.upper()} * FC_mul_mv_nsg);
    constexpr uint tile = {tile};
    const uint width = args.ne11;
    const uint x = tgpig.x;
    tgpig.x = tgpig.y * (gx / width) + (x / (width * tile)) * tile + x % tile;
    tgpig.y = (x / tile) % width;
"""
                + call
            )
        src[MV] = replace_once(
            shader, original, original + "\n" + wrapper[:i] + extra + "\n}"
        )
    anchor = '    snprintf(base, 256, "kernel_mul_mv_%s_%s%s", ggml_type_name(tsrc0), ggml_type_name(tsrc1), suffix);'
    condition = " || ".join(f"tsrc0 == GGML_TYPE_{t.upper()}" for t in types)
    src[DEVICE] = replace_once(
        src[DEVICE],
        anchor,
        f"""    if (op->op == GGML_OP_MUL_MAT && tsrc1 == GGML_TYPE_F32 &&
        ({condition}) && (ne11 == 2 || ne11 == 4 || ne11 == 8) &&
        ne12 == 1 && ne13 == 1 && ne01 % (nr0*nsg*ne11*{tile}) == 0) {{
        suffix = "_local";
        nr1 = {2 if mode == "twice" else 1};
    }}
"""
        + anchor,
    )
    return src


def patch_sources(raw, mode):
    return schedule(shared(raw, "q8pair"), mode)


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
