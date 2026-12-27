import os
from pathlib import Path

import pytest

from validation.gguf import build_int8_prompt as build

SOURCE = os.environ.get("MP_TEST_METAL_SRC")


def test_modes_are_separate_from_exact_builds():
    from validation.gguf import build_exact_stack as exact

    assert not set(build.MODES) & set(exact.MODES)
    assert all(m.startswith("int8") for m in build.MODES)
    with pytest.raises(ValueError):
        build.patch_sources({}, "exactStack")


@pytest.mark.skipif(not SOURCE, reason="needs the b13044 Metal sources")
def test_only_adds_an_early_return_to_the_exact_stack():
    raw = {f: (Path(SOURCE) / f).read_text() for f in build.HASHES}
    exact = {**raw, **build.parent.patch_sources(dict(raw), "exactStack")}
    for mode in build.MODES:
        out = {**raw, **build.patch_sources(dict(raw), mode)}
        changed = {f for f in out if out[f] != exact[f]}
        assert changed == {build.HOST, build.MATMUL, build.OPS, build.OBJC, build.BUFFER}
        # Existing kernels are untouched, new ones are appended.
        assert out[build.MATMUL].startswith(exact[build.MATMUL])
        assert out[build.HOST].count("if (mp_int8_encode(ctx, op)) return 1;") == 1
        assert ("MPTRACE INT8" in out[build.HOST]) == mode.endswith("Audit")
        assert not any("@STORED@" in t or "@TRACE@" in t for t in out.values())


@pytest.mark.skipif(not SOURCE, reason="needs the b13044 Metal sources")
def test_small_batches_and_scaled_weights_stay_exact():
    raw = {f: (Path(SOURCE) / f).read_text() for f in build.HASHES}
    host = build.patch_sources(raw, "int8Stored")[build.HOST]
    plan = host[host.index("static bool mp_int8_plan_for"):host.index("size_t ggml_metal_op_mp_int8_extra")]
    for guard in ("x->ne[1] < 1024", "ggml_get_src_scale(op, 0)", "op->view_src", "GGML_PREC_F32", "w->ne[1] < 1024"):
        assert guard in plan
