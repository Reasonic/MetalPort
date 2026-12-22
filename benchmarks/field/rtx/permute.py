import triton
import triton.language as tl


@triton.jit
def permute_bytes(a, b, control, out):
    i = tl.program_id(0) * 128 + tl.arange(0, 128)
    x = tl.load(a + i)
    y = tl.load(b + i)
    z = tl.load(control + i)
    v = tl.inline_asm_elementwise(
        "prmt.b32 $0, $1, $2, $3;",
        constraints="=r,r,r,r",
        args=[x, y, z],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    )
    tl.store(out + i, v)
