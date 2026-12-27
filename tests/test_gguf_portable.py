import os
from pathlib import Path

import pytest

from metalport.gguf import portable

needs_sources = pytest.mark.skipif("MP_TEST_METAL_SRC" not in os.environ, reason="needs the pinned Metal sources")
PLAIN = "kernel void plain(device float * x [[buffer(0)]]) {\n    x[0] = 1;\n}\n"
UNIT = "template<int R>\nkernel void unit(device float * x [[buffer(0)]]) {\n    mpp::tensor_ops::matmul2d<D> mm; // }\n}\n"
USES = 'typedef decltype(unit<64>) unit_t;\ntemplate [[host_name("unit64")]] kernel unit_t unit<64>;\n'


def balanced(text):
    return text.count("#ifdef " + portable.GUARD) == text.count("#endif")


def test_only_unit_kernels_and_what_refers_to_them_are_guarded():
    out = portable.guard(PLAIN + "\n" + UNIT + USES + "\n" + PLAIN.replace("plain", "after"))
    assert portable.unguarded(out) == [] and balanced(out)
    depth, where = 0, {}
    for line in out.splitlines():
        depth += line.startswith("#ifdef") - line.startswith("#endif")
        for name in ("void plain(", "void unit(", "typedef", "host_name", "void after("):
            if name in line:
                where[name] = depth
    assert where == {"void plain(": 0, "void unit(": 1, "typedef": 1, "host_name": 1, "void after(": 0}


def test_safe_sources_stay_byte_equal():
    guarded = f"#ifdef {portable.GUARD}\n{UNIT}#endif\n"
    comment = "// mpp::tensor_ops is not used here\n/* dextents\n*/\n" + PLAIN
    for text in (PLAIN, guarded, PLAIN + guarded, comment, ""):
        assert portable.guard(text) == text


def test_a_negated_guard_does_not_count():
    assert portable.unguarded(f"#ifndef {portable.GUARD}\n{UNIT}#endif\n")


def test_unfinished_unit_code_is_refused():
    with pytest.raises(ValueError):
        portable.guard("kernel void open() {\n  mpp::x y;\n")


def test_headers_may_not_need_the_unit():
    with pytest.raises(ValueError):
        portable.guard_all({"kernels/common.h": UNIT})
    host = "// mpp:: in C++ is left alone\n"
    assert portable.guard_all({"ggml-metal-ops.cpp": host}) == {"ggml-metal-ops.cpp": host}


def test_builds_target_the_same_macos_as_the_release(monkeypatch):
    monkeypatch.delenv("MACOSX_DEPLOYMENT_TARGET", raising=False)
    assert portable.environment()["MACOSX_DEPLOYMENT_TARGET"] == "13.3"
    monkeypatch.setenv("MACOSX_DEPLOYMENT_TARGET", "15.0")
    assert portable.environment()["MACOSX_DEPLOYMENT_TARGET"] == "15.0"


@needs_sources
def test_final_builds_compile_without_the_unit():
    from validation.gguf import build_modes, build_t_exact_prompt as exact

    root = Path(os.environ["MP_TEST_METAL_SRC"])
    for module, mode in ((exact, "exactAllRelease"), *((m, k) for k, m in build_modes.FAST.items())):
        raw = {name: (root / name).read_text() for name in module.HASHES}
        out = portable.guard_all(module.patch_sources(raw, mode))
        for name, text in out.items():
            if name.endswith(".metal"):
                assert portable.unguarded(text) == [], (mode, name)
