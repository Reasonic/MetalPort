"""Neural Engine models for short Muse prompts. Nothing here uses the GPU or the Neural Engine."""
import os
from pathlib import Path
from unittest.mock import patch

import pytest

from metalport.gguf import engine
from validation.gguf import build_modes, build_t_first as first, build_t_m2_prompt as m2, build_t_muse_halves as halves
from validation.gguf.build_prefill import HOST

SOURCE = os.environ.get("MP_TEST_METAL_SRC")
needs_source = pytest.mark.skipif(not SOURCE, reason="needs the pinned Metal sources")


@pytest.fixture(scope="module")
def raw():
    names = {**build_modes.hashes("exactAllRelease"), **build_modes.hashes("fastTileChain"), **halves.HASHES}
    return {name: (Path(SOURCE) / name).read_text() for name in names}


@needs_source
def test_only_fast_mode_in_pieces_gets_it(raw):
    for mode, pieces in (("fastTileChain", False), ("exactAllRelease", True)):
        assert "mp_first" not in "".join(build_modes.patch_sources(raw, mode, pieces=pieces).values())
    text = build_modes.patch_sources(raw, "fastTileChain", pieces=True)[m2.DEVICE]
    assert text.count("static struct mp_share_side * mp_first_side(") == 1 and "} mp_share_sides[%d];" % (4 + 2*len(first.SIZES)) in text
    assert "@" not in first.LEVEL.replace("@SIZES@", "").replace("@LEAST@", "").replace("@autoreleasepool", "")


@needs_source
def test_it_can_be_turned_off_and_is_only_for_prompts_in_one_piece(raw):
    text = build_modes.patch_sources(raw, "fastTileChain", pieces=True)[m2.DEVICE]
    assert text.count('getenv("MP_FIRST")') == 1 and "if (!mp_first_on() || !large->ready) return NULL;" in text and "least = MAX(v ? atoi(v) : 0, %d)" % first.LEAST in text and "if (tokens < mp_first_least()) return NULL;" in text
    assert text.count("if (t && !pieces && t->idle + t->rows + t->cores <= rows)") == 1
    assert {"MP_FIRST", "MP_FIRST_LEAST"} <= set(engine.SWITCHES)
    # The processor has no share where the large models give it none, as on the M5.
    assert "if (shorter && !like->cores) more[0] = more[1] = 0;" in text


@needs_source
def test_weights_go_where_the_short_model_reads_them(raw):
    """A model uses the last rows of the memory. Written to its start, the answers were wrong."""
    host = build_modes.patch_sources(raw, "fastTileChain", pieces=True)[HOST]
    assert host.count("{a.weights, ahead}") == 2
    # Only Qwen4's hand-over writes to the start. Its models take all rows, in memory of their own (build_t_qwen4_pieces).
    start = host.index("struct mp_read_work {")
    qwen4 = host[start:host.index("\n};\n", start)]
    assert qwen4.count("{a.weights, 0}") == host.count("{a.weights, 0}") == 1
    assert "v.ahead = p ? 0 : size_t(a.idle)*K;" in host


@needs_source
def test_no_prompt_waits_for_a_model(raw):
    """The first use of a model on a Mac took 3 seconds."""
    text = build_modes.patch_sources(raw, "fastTileChain", pieces=True)[m2.DEVICE]
    side = text[text.index("static struct mp_share_side * mp_first_side("):text.index("bool mp_share_open(ggml_metal_encoder_t encoder,")]
    assert "mp_share_load(" not in side and "__atomic_load_n(&s->ready, __ATOMIC_ACQUIRE)" in side
    load = text[text.index("static void mp_first_load("):text.index("static struct mp_share_side * mp_first_side(")]
    assert load.index("if (mp_first_sizes[i] < mp_first_least()) continue;") < load.index("dispatch_async(queue") < load.index("mp_share_load(") < load.index("__atomic_store_n(&s->ready") and "if (mp_first_on() == 2) dispatch_sync" in load


def test_rows_fit():
    assert list(first.SIZES) == sorted(first.SIZES) and first.LEAST > 64
    assert list(first.M5_SIZES) == list(first.SIZES)
    for rows in (*first.SIZES.values(), *first.M5_SIZES.values()):
        for (total, whole), part, cores in zip(((19968, 15360), (6656, 5120)), rows, first.CORES):
            assert part % 256 == 0 and cores % 64 == 0          # blocks of the Neural Engine and of the processor
            assert part <= whole and part + cores < total           # the GPU always has some
    assert len(first.names()) == len(set(first.names())) == 2*len(first.SIZES) and not set(first.names()) & set(halves.NAMES)


def test_the_m5_uses_them_from_350_tokens_on(tmp_path):
    """They made a 190-token question slower there, 674 instead of 583 ms, and 450 tokens faster, 1,113 instead of 1,461."""
    (tmp_path / "share/m5").mkdir(parents=True)
    for chip, value in (("Apple M5", "350"), ("Apple M4 Max", None)):
        with patch.object(engine, "_chip", return_value=chip.split()), patch.object(engine, "_macos", return_value=26):
            more = engine._pieces(tmp_path, {})
            assert more.get("MP_FIRST_LEAST") == value and "MP_FIRST" not in more
            assert more["MP_SHARE"] == str(tmp_path / ("share/m5" if value else "share"))
            assert engine._pieces(tmp_path, {"MP_FIRST_LEAST": "128"}).get("MP_FIRST_LEAST", "128") == "128"


def test_a_build_needs_the_models_of_both_chips(tmp_path):
    for part in ("", "m5"):
        for name in (*halves.NAMES, *first.names()):
            assert not first.complete(tmp_path)
            (tmp_path / part / name).mkdir(parents=True)
    assert first.complete(tmp_path)
