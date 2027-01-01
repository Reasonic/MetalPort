"""No GPU memory goes back while queued draft steps still use it. Both modes, every score bit stays the same.

Qwen4's draft steps are queued without waiting (t_cycle_chain.h, "hold"), and ggml_metal_synchronize returns at once in that time. ggml's allocator
relies on it: it waits, frees a compute buffer and takes a larger one. llama.cpp reserves its largest graph at the start, so its own scheduler never
did that here. The kept graphs of build_t_qwen4_graphs have small schedulers of their own, and the draft's memory view grows with every 256 tokens.
A draft step that crossed such a border freed the buffer of the steps before it, and the request failed with "Invalid Resource".
Now a buffer that is freed waits for the queue first. A pick that is still to be sent reads the last graph's scores, so it is sent before. Nothing
else waits: memory is freed between draft steps only when a graph outgrows its buffer, once for a graph and 256 tokens.
"""
from .build_moe import replace_once

CONTEXT, DEVICE = "ggml-metal-context.m", "ggml-metal-device.m"
MARK = "static void mp_chain_hold(bool on) {\n"
FREE = "void ggml_metal_buffer_free(ggml_metal_buffer_t buf) {\n    @autoreleasepool {\n"
CODE = """// Before GPU memory goes back, see validation/gguf/build_t_chain_free.py
static void mp_chain_flush(void);
void mp_chain_settle(void) {
    if (!mp_chain.ready) return;
    if (mp_chain.hold) mp_chain_flush();        // sends a waiting pick, and its buffer comes after everything in the queue
    if (mp_chain.last) [mp_chain.last waitUntilCompleted];
}

"""


def apply(src):
    return {**src, CONTEXT: replace_once(src[CONTEXT], MARK, CODE + MARK),
            DEVICE: replace_once(src[DEVICE], FREE, "void mp_chain_settle(void);\n" + FREE + "        mp_chain_settle();      // queued draft steps may still use it\n")}
