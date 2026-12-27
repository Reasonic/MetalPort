"""Publish immutable Metal pipeline hits for concurrent host encoders."""

from . import build_proof
from .build_moe import build_variants, replace_once

MODES = ("control", "pipelineReady")
OBJC = "ggml-metal-device.m"
HASHES = {
    **build_proof.HASHES,
    OBJC: "c02cf1fa17e8a62c079658840b316ca774e0a9f567ac9ca0320c2ce44aed9087",
}

# The b13044 library owns every pipeline until library destruction. The sole
# writer is the original compilation path under lib->lock. Only the first
# successful pipeline per bucket is published. No replacement or reclamation.
READY = """
#include <string.h>
enum { MP_READY_COUNT = 512 };
struct mp_ready_slot {
    _Atomic(ggml_metal_pipeline_t) pipeline;
    char name[128];
};

static void mp_ready_init(struct mp_ready_slot * slots) {
    for (unsigned i = 0; i < MP_READY_COUNT; ++i)
        atomic_init(&slots[i].pipeline, NULL);
}

static struct mp_ready_slot * mp_ready_find(struct mp_ready_slot * slots, const char * name) {
    size_t n = strlen(name);
    if (n >= sizeof(slots[0].name)) return NULL;
    // Hash whole words, including specialization suffixes. Collisions only
    // affect coverage, as every hit also needs a complete name comparison.
    uint32_t h = (uint32_t)n;
    while (n >= 4) {
        uint32_t word;
        n -= 4;
        memcpy(&word, name + n, sizeof(word));
        h = (h ^ word) * 2654435761u;
    }
    while (n) h = (h ^ (uint8_t)name[--n]) * 2654435761u;
    return slots + (h >> 23);
}

static ggml_metal_pipeline_t mp_ready_get(struct mp_ready_slot * slots, const char * name) {
    struct mp_ready_slot * slot = mp_ready_find(slots, name);
    if (!slot) return NULL;
    ggml_metal_pipeline_t p = atomic_load_explicit(&slot->pipeline, memory_order_acquire);
    return p && strcmp(slot->name, name) == 0 ? p : NULL;
}

static void mp_ready_publish_locked(struct mp_ready_slot * slots, const char * name,
                                    ggml_metal_pipeline_t p) {
    struct mp_ready_slot * slot = mp_ready_find(slots, name);
    if (slot && p && !atomic_load_explicit(&slot->pipeline, memory_order_relaxed)) {
        memcpy(slot->name, name, strlen(name) + 1);
        atomic_store_explicit(&slot->pipeline, p, memory_order_release);
    }
}
"""

GET = """    ggml_metal_pipeline_t ready = mp_ready_get(lib->mp_ready, name);
    if (ready) {
        return (struct ggml_metal_pipeline_with_params) { .pipeline = ready };
    }

"""


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = build_proof.patch_sources(raw, "control")
    if mode == "control":
        return src
    objc = src[OBJC]
    anchor = "struct ggml_metal_library {"
    objc = replace_once(
        objc,
        anchor,
        READY + anchor + "\n    struct mp_ready_slot mp_ready[MP_READY_COUNT];",
    )
    for whitespace in (" ", "      "):
        init = f"    res->pipelines{whitespace}= ggml_metal_pipelines_init();"
        objc = replace_once(objc, init, init + "\n    mp_ready_init(res->mp_ready);")
    getter = "struct ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline(ggml_metal_library_t lib, const char * name) {\n"
    objc = replace_once(objc, getter, getter + GET)
    add = "        ggml_metal_pipelines_add(lib->pipelines, name, res.pipeline);"
    src[OBJC] = replace_once(
        objc,
        add,
        add + "\n        mp_ready_publish_locked(lib->mp_ready, name, res.pipeline);",
    )
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
