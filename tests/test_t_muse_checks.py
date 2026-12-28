"""The route of build_t_muse_checks: 9 to 16 rows of Q4_K on the matrix unit. The kernel itself needs a GPU (t_muse_rows.mm)."""
import os
import re
from pathlib import Path

import pytest

from validation.gguf import build_t_muse as muse
from validation.gguf import build_t_muse_checks as checks


@pytest.fixture
def raw():
    root = os.environ.get("MP_TEST_METAL_SRC")
    if not root:
        pytest.skip("needs the pinned Metal sources")
    return {name: (Path(root) / name).read_text() for name in checks.HASHES}


def test_only_the_host_and_the_matrix_kernels_change(raw):
    base, new = muse.patch_sources(dict(raw), "museWideWalk"), checks.patch_sources(dict(raw), "museFewHalf")
    assert {name for name in base if base[name] != new[name]} == {checks.HOST, checks.MATMUL}
    assert new[checks.MATMUL].startswith(base[checks.MATMUL])


def test_the_host_asks_for_kernels_that_exist(raw):
    new = checks.patch_sources(raw, "museFewHalf")
    names = re.findall(r'mp_late_pipeline\(ctx, "(\w+)"\)', checks.HOST_CODE)
    assert len(names) == 2 and all(new[checks.MATMUL].count(f"kernel void {name}(") == 1 for name in names)
    assert "@TRACE@" not in new[checks.HOST]


def test_memory_and_order_of_the_routes(raw):
    host = checks.patch_sources(raw, "museFewHalf")[checks.HOST]
    assert "x->ne[1] < 9 || x->ne[1] > 16" in host                                # 1 to 8 rows stay with stock
    assert host.count("std::max(mp_muse_extra(op), mp_check_extra(op))") == 1     # both routes need memory behind the output
    assert host.index("if (mp_check_encode(ctx, op)) return 1;") < host.index("if (mp_int8_encode(ctx, op)) return 1;")


def test_threadgroup_memory_fits_the_kernel():
    sizes = dict(re.findall(r"(TOKENS|TILE|GROUPS|BATCH) = (\d+)", checks.KERNELS))
    tokens, tile, groups, batch = (int(sizes[k]) for k in ("TOKENS", "TILE", "GROUPS", "BATCH"))
    found = [eval(x) for x in re.findall(r"set_threadgroup_memory_size\(enc, ([\d*]+), \d\)", checks.HOST_CODE)]
    assert found == [tile*tokens*4, tile*batch*8, tokens*batch*4]
    assert f"dims[1]/{tile}, 1, {32*groups}, 1, 1);" in checks.HOST_CODE
