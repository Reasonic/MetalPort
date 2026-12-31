"""Lets one check hold a tree of guesses instead of a chain. A change of llama.cpp's cache code, for fast mode built with --pieces.

A draft is often unsure between two tokens. A chain has to pick one of them, and if it is wrong, all later guesses are lost. A tree keeps the
second choice as a branch of its own. All rows of a check cost the same, so on recorded drafts of Muse a tree of seven guesses keeps 4.26 tokens
per step instead of 3.95 (docs/SPLASH_MUSE.md, "A tree of guesses").

All rows stay in sequence 0, and rows at the same depth share a position. Two functions make that a tree:

  mp_tree_rows(parents, n)   For the next batch of exactly n rows: row i sees the stored text, itself and its ancestors, but no other row of the
                             batch. parents[i] is the row before it, or -1. n = 0 ends this. Rows must be ordered by position.
  mp_tree_drop(rows, n)      The next llama_memory_seq_rm of that sequence also removes these rows of the last such batch, whatever their position.

Every cache of the context follows, also the one with a sliding window. Without a call nothing changes. One thread, one context at a time.
Branches leave holes in the cache, which the next batch fills. So the order of the stored rows changes and scores round differently: fast mode only.
"""
from metalport.gguf.build_moe import replace_once

CACHE = "src/llama-kv-cache.cpp"

STATE = """
// MetalPort: a batch whose rows form a tree. See validation/gguf/build_t_tree.py
static std::vector<int32_t> mp_parents, mp_dropped;
static std::unordered_map<const void *, std::vector<uint32_t>> mp_placed;    // the cells of the last tree, for each cache

extern "C" LLAMA_API void mp_tree_rows(const int32_t * parents, int32_t n) {
    mp_parents.assign(parents, parents + n);
    if (n > 0) { mp_placed.clear(); mp_dropped.clear(); }
}

extern "C" LLAMA_API void mp_tree_drop(const int32_t * rows, int32_t n) { mp_dropped.assign(rows, rows + n); }

template<typename T>
static void mp_tree_mask(T * data, int64_t columns, const std::vector<uint32_t> & cells) {
    const T drop = llama_cast<T>(-INFINITY);
    const int n = int(mp_parents.size());
    for (int i = 0; i < n; ++i) {
        std::vector<bool> seen(n, false);
        for (int j = i; j >= 0; j = mp_parents[j]) seen[j] = true;
        for (int j = 0; j < n; ++j) if (!seen[j]) data[i*columns + cells[j]] = drop;
    }
}
"""

PLACE = """    if (!mp_parents.empty() && ubatch.n_tokens == mp_parents.size()) {
        GGML_ASSERT(sinfo.n_stream() == 1);
        mp_placed[this] = {sinfo.idxs[0].begin(), sinfo.idxs[0].end()};
    }

"""

DROP = """
    if (const auto placed = mp_placed.find(this); placed != mp_placed.end() && seq_id >= 0) {
        auto & cells = v_cells[seq_to_stream[seq_id]];
        auto & head  = v_heads[seq_to_stream[seq_id]];
        for (const int32_t row : mp_dropped) {
            const uint32_t cell = placed->second.at(row);
            if (cells.is_empty(cell) || !cells.seq_has(cell, seq_id)) continue;
            if (cells.seq_rm(cell, seq_id) && cell < head) head = cell;
        }
        mp_placed.erase(placed);
    }
"""

MASK = """
    if (!mp_parents.empty() && ubatch->n_tokens == mp_parents.size() && attn_mask.raw && attn_mask.raw->buffer) {
        ggml_tensor * dst = attn_mask.raw;
        GGML_ASSERT(causal_attn && !(attn_mask.rows && attn_mask.rows->buffer) && dst->ne[3] == 1);
        const std::vector<uint32_t> cells(sinfos[i_cur].idxs[0].begin(), sinfos[i_cur].idxs[0].end());
        if (dst->type == GGML_TYPE_F16) mp_tree_mask((ggml_fp16_t *) dst->data, dst->ne[0], cells);
        else                            mp_tree_mask((float *) dst->data, dst->ne[0], cells);
    }
"""


def cache(s):
    s = replace_once(s, "#include <unordered_map>\n", "#include <unordered_map>\n" + STATE)
    s = replace_once(s, "    // keep track of the max sequence position that we would overwrite with this ubatch\n", PLACE + "    // keep track of the max sequence position that we would overwrite with this ubatch\n")
    at = "    GGML_ASSERT(seq_id == -1 || (seq_id >= 0 && (size_t) seq_id < seq_to_stream.size()));\n"
    start = s.index("bool llama_kv_cache::seq_rm(")
    end = s.index("\n}\n", start)
    s = s[:start] + replace_once(s[start:end], at, at + DROP) + s[end:]
    call = "    kv->set_input_attn_mask(attn_mask, ubatch, causal_attn);\n"
    return replace_once(s, call, call + MASK)


def sources():
    """The changed file of llama.cpp, for build_replay_prune."""
    return {CACHE: cache}
