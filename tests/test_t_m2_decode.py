"""One-token changes for M1 to M4: which mode gets which part, and when the parts stay off."""
import os
from pathlib import Path

import pytest

from validation.gguf import build_modes as modes, build_t_m2_decode as build

SOURCE = os.environ.get("MP_TEST_METAL_SRC")
needs_sources = pytest.mark.skipif(not SOURCE, reason="needs the pinned Metal sources")
RANKED = ("mp_rank_", "MP_M2_RANK", "mp_head_stored")


def sources(mode, ranked=False):
    return modes.patch_sources({f: (Path(SOURCE) / f).read_text() for f in modes.hashes(mode)}, mode, ranked)


@needs_sources
@pytest.mark.parametrize("mode", modes.FAST)
def test_the_ranked_copy_stays_ready_for_the_gpu(mode):
    """The copy belongs to the residency set of the weights it was made from. No gain in speed was shown for this."""
    obj = sources(mode, True)[build.OBJC]
    store = obj.split("struct ggml_metal_buffer_id mp_head_stored(")[1].split("\n}\n")[0]
    assert store.index("mp_head_resident(buf, data);") > store.index("if (!ok)")
    keep = obj.split("static void mp_head_resident(")[1].split("\n}\n")[0]
    steps = ("rsets->lock lock]", "addAllocation:data]", "rset commit]", "rset requestResidency]", "rsets->lock unlock]")
    assert [keep.index(s) for s in steps] == sorted(keep.index(s) for s in steps)
    assert "GGML_METAL_HAS_RESIDENCY_SETS" in keep and "@available(macOS 15.0" in keep


@needs_sources
@pytest.mark.parametrize("mode", (modes.EXACT, *modes.FAST))
def test_every_mode_gets_the_lossless_parts(mode):
    src = sources(mode)
    assert "int mp_m2_step(" in src[build.HOST] and "kernel_mp_step_conv" in src[build.SSM]
    for name, file in (("ROWS", build.DEVICE), ("STEP", build.HOST), ("CHUNKS", build.CONTEXT), ("READS", build.CONTEXT)):
        assert f'"{name}")' in src[file]


@needs_sources
def test_exact_mode_has_no_ranked_head():
    text = "".join(sources(modes.EXACT).values())
    assert not [name for name in RANKED if name in text]


@needs_sources
@pytest.mark.parametrize("mode", modes.FAST)
def test_the_ranked_head_is_only_in_fast_builds_that_ask_for_it(mode):
    text = "".join(sources(mode).values())
    assert not [name for name in RANKED if name in text]
    text = "".join(sources(mode, True).values())
    assert all(name in text for name in RANKED)


@needs_sources
def test_parts_stay_off_on_chips_with_a_matrix_unit():
    src = sources("fastTileChain", True)
    for file in (build.HOST, build.DEVICE, build.CONTEXT):
        body = src[file].split("static bool mp_m2_part(")
        assert len(body) == 2                      # one switch per file
        assert "has_tensor" in body[1].split("\n}")[0] and "return false" in body[1].split("\n}")[0]
    assert src[build.HOST].index("static bool mp_m2_part(") < src[build.HOST].index("bool mp_rank_encode(")
    assert 'mp_m2_part(ctx->dev, "RANK")' in src[build.HOST]


def test_worker_ranks_only_direct_requests_without_an_audit():
    cpp, _ = build.worker_sources()
    assert cpp.count('rank_scores(mode == "direct" && !audit)') == 1
    # It is set for every request, so an earlier request cannot leave it on.
    assert cpp.index("rank_scores(mode") < cpp.index("Snapshot * hit")


def test_unknown_mode_is_refused():
    with pytest.raises(ValueError):
        modes.patch_sources({}, "other")


@needs_sources
def test_one_large_command_buffer_stays_on_the_m2():
    """MP_M2_UNIT=1 turns the parts on for other chips, but there the chip waited for this one."""
    src = sources("fastTileChain", True)[build.CONTEXT]
    assert 'const bool chunks = single && ggml_metal_device_get_props(ctx->dev)->gpu_family == 8 && mp_m2_part(ctx->dev, "CHUNKS")' in src
    assert 'chunks && i0 > 64 ? gf->n_nodes : 256' in src
