"""The wait of build_t_chain_free before GPU memory goes back. The run on the graphics chip is validation/gguf/t_chain_free.cpp."""
import os
from pathlib import Path

import pytest

from validation.gguf import build_modes, build_t_chain_free as free

ROOT = Path(__file__).parents[1]
METAL = Path(os.environ.get("MP_TEST_METAL_SRC", ROOT / ".cache/qwen4-bench/iq4-60/llama.cpp-b13044/ggml/src/ggml-metal"))


@pytest.fixture(scope="module", params=["exact", "fast", "fast with pieces"])
def sources(request):
    if not METAL.exists():
        pytest.skip("needs llama.cpp's source")
    raw = {str(p.relative_to(METAL)): p.read_text() for p in METAL.glob("**/*") if p.is_file()}
    return build_modes.patch_sources(raw, build_modes.EXACT if request.param == "exact" else "fastTileChain", pieces=request.param == "fast with pieces")


def body(text, start):
    at = text.index(start)
    return text[at:text.index("\n}\n", at)]


def test_every_buffer_waits_before_it_is_freed(sources):
    text = body(sources[free.DEVICE], "void ggml_metal_buffer_free(ggml_metal_buffer_t buf) {")
    assert text.index("mp_chain_settle();") < text.index("release]")
    assert text.index("mp_chain_settle();") < text.index("ggml_metal_device_rsets_rm(")


def test_a_waiting_pick_goes_first_and_nothing_waits_without_queued_steps(sources):
    context = sources[free.CONTEXT]
    text = body(context, "void mp_chain_settle(void) {")
    assert text.index("if (!mp_chain.ready) return;") < text.index("if (mp_chain.hold) mp_chain_flush();") < text.index("waitUntilCompleted")
    # flush() keeps its command buffer as the last one, so the wait covers the whole queue
    assert "mp_chain_encode_pick(cb);" in (flush := body(context, "static void mp_chain_flush(void) {")) and "mp_chain_track(cb);" in flush
    assert context.count("mp_chain_settle") == 1       # only freed memory calls it, no step of its own


def test_ggml_still_frees_only_after_its_own_wait():
    alloc = METAL.parents[0] / "ggml-backend.cpp"
    if not alloc.exists():
        pytest.skip("needs llama.cpp's source")
    text = body(alloc.read_text(), "static bool ggml_backend_sched_alloc_splits(")
    assert text.index("ggml_backend_synchronize(sched->backends[i]);") < text.index("ggml_gallocr_reserve_n(")      # the wait that hold turns off
