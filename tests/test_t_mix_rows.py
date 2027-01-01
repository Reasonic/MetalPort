"""The mixing weights of 5 to 8 rows use the 4-row kernel with more columns and nothing else."""
import pytest

from validation.gguf import build_t_mix_rows as mix, build_t_prompt_few as few
from validation.gguf.build_prefill import HOST


def test_the_kernel_is_the_one_for_four_rows_with_more_columns():
    text = mix.shader()
    body = text[text.index("    constexpr short NR0"):text.index("typedef decltype")].strip()
    four = few.MIX4_SHADER[few.MIX4_SHADER.index("    constexpr short NR0"):].strip()
    assert body.replace("c < M;", "c < 4;").replace("sumf[M]", "sumf[4]") == four
    assert [f'"kernel_mp_few_mix{m}"' in text for m in range(2, 9)] == [False, True, False, True, True, False, False]


def test_it_runs_before_the_four_row_branch_and_needs_it():
    out = mix.apply({HOST: "a\n" + few.MIX4_RUN + "b\n", mix.MATVEC: "x"})
    assert out[HOST].index("kernel_mp_few_mix\"") < out[HOST].index("kernel_mp_few_mix4") and out[mix.MATVEC].startswith("x\n")
    with pytest.raises(ValueError):
        mix.apply({HOST: "", mix.MATVEC: ""})
