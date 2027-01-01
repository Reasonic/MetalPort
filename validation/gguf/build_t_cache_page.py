"""A longer page for the cache: new graphs after 1,024 tokens instead of 256. Fast mode only, off unless MP_CACHE_PAGE says how long.

llama.cpp b13044 shows its graphs the cache rounded up to 256 places, and Qwen4's index its pools rounded up to 64. A graph fits one length only. So with a
graph for each number of checked rows (build_t_qwen4_graphs) an answer builds up to eight new ones after every 256 tokens, about 5 ms each on an M4 Max
while the graphics chip waits: 19 to 21 of about 150 checks in answers of 500 tokens, about 0.6 ms a step (31 December 2026).
MP_CACHE_PAGE=1024 rounds up to 1,024 places and 256 pools, so this happens a quarter as often. The places behind the text stay hidden, but a sum over a
longer row may be added up in another order. So the engine drops the switch in exact mode. Any value other than 512, 1024, 2048 and 4096 means 256.
"""
from metalport.gguf.build_moe import replace_once

CACHE = "src/llama-kv-cache.cpp"
POOLS = "src/llama-memory-hybrid-idx.cpp"

CODE = r"""
static uint32_t mp_cache_page() {
    static const uint32_t page = [] {
        const char * s = std::getenv("MP_CACHE_PAGE");
        const int n = s ? std::atoi(s) : 0;
        return uint32_t(n == 512 || n == 1024 || n == 2048 || n == 4096 ? n : 256);
    }();
    return page;
}
"""


def add(text, before):
    text = replace_once(text, before, CODE + "\n" + before)
    return text if "#include <cstdlib>" in text else "#include <cstdlib>\n" + text


def cache(text):
    text = replace_once(text, "    const uint32_t n_pad = 256;\n", "    const uint32_t n_pad = mp_cache_page();\n")
    text = replace_once(text, "    const uint32_t n_pad_cur = 256;\n", "    const uint32_t n_pad_cur = mp_cache_page();\n")
    return add(text, "uint32_t llama_kv_cache::get_n_kv(const slot_info & sinfo) const {\n")


def pools(text):
    text = replace_once(text, "    return std::max<uint32_t>(64u, GGML_PAD(n_pool + 1, 64u));\n",
                        "    const uint32_t page = mp_cache_page()/4;\n    return std::max<uint32_t>(page, GGML_PAD(n_pool + 1, page));\n")
    return add(text, "// The last padded pool is always unused.\n")


def joined(others):
    """The changed files of other parts and these, for build_replay_prune. Where both change a file, the others go first."""
    assert POOLS not in others
    first = others.get(CACHE, lambda text: text)
    return {**others, CACHE: lambda text: cache(first(text)), POOLS: pools}
