"""Cheaper checks of 2 to 8 rows for Qwen4 in fast mode. Work in progress."""
from metalport.gguf.build_moe import replace_once
from .build_prefill import CONTEXT


def trace(src):
    """MP_CHECK_TRACE=1 prints the times of each command buffer of a graph."""
    s = src[CONTEXT]
    s = replace_once(s, "    if (!mp_chain.trace) return;\n    const double at", "    static int mine = -1;\n    if (mine < 0) mine = getenv(\"MP_CHECK_TRACE\") != NULL;\n    if (!mp_chain.trace && !mine) return;\n    const double at")
    return {**src, CONTEXT: s}


def apply(src):
    return trace(src)
