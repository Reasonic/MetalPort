import triton
import triton.language as tl


@triton.jit
def scatter(X, Out, N, Banks, BLOCK: tl.constexpr, OP: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < N
    x = tl.load(X + i, mask=mask, other=0)
    dst = Out + (i % Banks)
    if OP == 0:
        tl.atomic_add(dst, x, mask=mask, sem="relaxed", scope="gpu")
    if OP == 1:
        tl.atomic_or(dst, x, mask=mask, sem="relaxed", scope="gpu")
    if OP == 2:
        tl.atomic_and(dst, x, mask=mask, sem="relaxed", scope="gpu")
    if OP == 3:
        tl.atomic_xor(dst, x, mask=mask, sem="relaxed", scope="gpu")
    if OP == 4:
        tl.atomic_min(dst, x, mask=mask, sem="relaxed", scope="gpu")
    if OP == 5:
        tl.atomic_max(dst, x, mask=mask, sem="relaxed", scope="gpu")


@triton.jit
def observe(X, Out, Old, N, Banks, BLOCK: tl.constexpr, OP: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < N
    x = tl.load(X + i, mask=valid, other=0)
    dst = Out + (i % Banks)
    if OP == 0:
        old = tl.atomic_add(dst, x, mask=valid, sem="relaxed", scope="gpu")
    else:
        old = tl.atomic_xchg(dst, x, mask=valid, sem="relaxed", scope="gpu")
    tl.store(Old + i, old, mask=valid)
