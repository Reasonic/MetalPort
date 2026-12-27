"""build_t_decode_few: the kernel is an addition, tried after every other path and before the ordinary kernel."""
import os
from pathlib import Path

import pytest

from validation.gguf import build_t_decode_few as few

SRC = Path(os.environ.get("MP_TEST_METAL_SRC", ""))
pytestmark = pytest.mark.skipif(not (SRC / "ggml-metal-ops.cpp").exists(), reason="set MP_TEST_METAL_SRC")


@pytest.mark.parametrize("mode", few.MODES)
def test_only_adds(mode):
    raw = {name: (SRC / name).read_text() for name in few.HASHES}
    name, kind = few.split(mode)
    parent, base = few.PARENTS[name]
    before, after = parent.patch_sources(raw, base), few.patch_sources(raw, mode)
    assert {k for k in after if after[k] != before.get(k)} == {few.TENSOR, few.HOST}
    assert after[few.TENSOR] == before[few.TENSOR] + few.KERNEL
    host = after[few.HOST]
    assert host.index("static bool mp_few_encode(") < host.index("static int ggml_metal_op_mul_mat_impl(")
    call = host.index("if (mp_few_encode(ctx, op)) return 1;")
    assert host.index("if (mp_slim_encode(ctx, op)) return 1;") < call < host.index("ggml_metal_library_get_pipeline_mul_mm(lib, op);")
    assert ("MP_FEW %s" in host) == (kind == "Audit")
    assert "MP_FEW_LIMIT" not in host


def test_tile_sizes():
    """Eight weight rows of 64 values are 32 blocks of 16: one per lane, and 1 KB as half or bfloat."""
    assert 8*64 == 32*16 and 8*64*2 == 1024
    # Below the limit the ordinary kernel cannot fill 40 cores twice over; above it nothing changes.
    groups = lambda m, n: ((m + 63)//64)*((n + 63)//64)
    assert groups(260, 17) == 5 and groups(2048, 128) < few.LIMIT <= groups(12288, 17)
