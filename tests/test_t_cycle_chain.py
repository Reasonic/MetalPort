import os, random
from pathlib import Path

import pytest

from validation.gguf import build_t_cycle_chain as chain
from validation.gguf import build_t_cycle_worker as worker
from validation.gguf import build_t_prompt_short as short

SRC = os.environ.get("MP_TEST_METAL_SRC")


@pytest.mark.skipif(not SRC, reason="needs the pinned Metal sources")
def test_library_patch_only_touches_the_submission_path():
    raw = lambda: {n: (Path(SRC) / n).read_text() for n in chain.HASHES}
    base, got = short.patch_sources(raw(), "shortAll"), chain.patch_sources(raw(), "chain")
    assert {n for n in base if base[n] != got[n]} == {chain.CONTEXT, chain.BACKEND, chain.MISC}
    # Existing kernels are untouched, new ones follow them.
    assert got[chain.MISC].startswith(base[chain.MISC])
    text = got[chain.CONTEXT]
    assert text.count("if (i0 == 0) mp_chain_before(cmd_buf);") == 1
    assert text.count("mp_chain_after(cmd_buf);") == 1
    # The selection is encoded before the copies that overwrite the same memory.
    body = text[text.index("static void mp_chain_before("):]
    assert body.index("mp_chain_encode_pick(cb)") < body.index("copyFromBuffer")
    with pytest.raises(ValueError):
        chain.patch_sources(raw(), "other")


def test_worker_keeps_the_old_cycle_as_a_fallback():
    cpp, header = worker.sources("chainpick")
    assert "id = target.choose(j,size,digest);" in cpp and "id = mp_pick(row,size);" in cpp
    assert "replay(tokens,pos,count);" in header and "if (chain.drafts && depth > 1)" in header
    # Nothing leaves reads or writes deferred outside a scope.
    assert "hold(true)" not in cpp + header and "grab(true)" not in cpp + header
    with pytest.raises(ValueError):
        worker.sources("other")



def test_selection_matches_the_first_maximum():
    """The kernel logic on the CPU: 32 lanes, blocks of 512, ties to the lowest index."""
    def pick(x):
        parts = []
        for g in range((len(x) + 511) // 512):
            lanes = []
            for t in range(32):
                top, at = float("-inf"), 0xffffffff
                for i in range(g * 512 + t * 16, min(g * 512 + t * 16 + 16, len(x))):
                    if x[i] > top: top, at = x[i], i
                lanes.append((top, at))
            best = max(l[0] for l in lanes)
            parts.append((best, min(l[1] for l in lanes if l[0] == best)))
        best = max(p[0] for p in parts)
        return min(p[1] for p in parts if p[0] == best)
    rng = random.Random(3)
    for n in (1, 511, 512, 513, 5000):
        for spread in (2, 1000):
            x = [float(rng.randrange(spread)) for _ in range(n)]
            assert pick(x) == x.index(max(x))


def test_worker_reads_prompt_rows_from_the_gpu_buffer_only_when_it_exists():
    cpp, header = worker.sources("chainpick")
    assert "llama_set_embeddings_nextn_dev(target.ctx.get(),true)" in header
    # The copying path is still there, and the buffer is released only after the draft has read it.
    assert "replay(input.data()+pos,pos,end-pos);" in header
    prefill = header[header.index("double prefill("):header.index("void replay_rows(")]
    assert prefill.index("if (tail) llama_synchronize(draft.ctx.get());") < prefill.index("llama_set_embeddings_nextn(ctx,true,true);")
    assert "llama_batch_ext_set_embd_state_row(b, i, i ? i-1 : initial)" in cpp


def test_stacked_builds_name_known_parents():
    from validation.gguf import build_t_cycle_stack as stack
    assert all(mode in parent.MODES for parent, mode in stack.PARENTS.values())
    with pytest.raises(ValueError):
        stack.patch_sources({}, "chain")


def test_short_prompts_do_not_allocate_the_row_buffer():
    _, header = worker.sources("chainlong")
    reset = header[header.index("void reset(bool enabled)"):header.index("size_t checkpoint_size()")]
    assert "nextn_dev" not in reset and "rows = false;" in reset
    assert "end-pos >= 1024" in header
