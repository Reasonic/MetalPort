"""The delta net in 16 bits: room for its inputs behind the first tokens, and one place for every change."""
from validation.gguf import build_t_delta_half as half
from validation.gguf import build_t_prompt_front as front


def test_pieces_fit_together():
    block = "".join(old for old, _ in half.EDITS[:5])
    host = half.START + half.MEMBER + "\n" + front.CODE + block
    out = half.apply({half.HOST: host, half.SHADERS: "x", half.MATMUL: "y"})
    made = out[half.HOST] + out[half.SHADERS] + out[half.MATMUL]
    assert "@F@" not in made and made.index("mp_half_plan(ggml_metal_op_t") < made.index("static bool mp_front_run") and 'std::strstr(no, "HALF")' in made and made.count(half.SWITCH) == 1 and "if (!mp_half_on() ||" in made
    for name in ("kernel_mp_front_half", "kernel_mp_half_plan", "kernel_mp_half_apply"):
        assert made.count("kernel void " + name + "(") == 1


def test_the_halves_fit_behind_the_first_tokens():
    row = 8192*4
    for tokens in (2*half.FIRST, 256, 2048):
        assert half.FIRST*row + tokens*row//2 <= tokens*row
    assert half.FIRST % 8 == 0 and half.FIRST > 15       # whole groups of 8, and all tokens of the ordinary kernel
