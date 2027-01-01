"""Convolution and norms of a prompt in one step: declared before its first use, and the two norms are skipped only where it ran."""
from validation.gguf import build_t_prompt_front as front


def test_pieces_fit_together():
    out = front.apply({front.HOST: "struct x {\n" + front.MEMBER + "\n};\n" + front.RUN + "}\n// GET_ROWS of three history rows, CONCAT with the new rows\n" + front.SKIP, front.SHADERS: "x"})
    host = out[front.HOST]
    assert host.index(front.DECLARE) < host.index("if (mp_front_run(ctx, idx, cat)) return;") < host.index("// idx: the convolution's first node")
    assert host.index("mp_has(ctx->mp_front, node)) return 1;") < host.index(front.SKIP)
    assert "kernel void kernel_mp_front(" in out[front.SHADERS]


def test_heads_are_told_apart():
    """The kernel's unsigned test for a head of query or key, as a plain calculation."""
    for q, k, heads in ((0, 16, 16), (16, 0, 16), (32, 48, 16)):
        for h in range(64):
            first = (h - q) % 2**32 < heads
            second = (h - k) % 2**32 < heads
            assert first == (q <= h < q + heads) and second == (k <= h < k + heads)
