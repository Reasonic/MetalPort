"""Rebind offsets on unchanged Metal buffer slots within the same encoder."""
from . import build_proof
from .build_moe import build_variants, replace_once

OBJC = "ggml-metal-device.m"
HASHES = {**build_proof.HASHES, OBJC: "c02cf1fa17e8a62c079658840b316ca774e0a9f567ac9ca0320c2ce44aed9087"}
MODES = ("control", "bufferOffsets")

# Encoder allocation is zero-initialized. Slots belong only to this encoder.
FIELDS = """
    const void * mp_resource[16];
    size_t mp_offsets[16];"""
BYTES = "    [encoder->obj setBytes:data length:size atIndex:idx];"
FULL = "    [encoder->obj setBuffer:buffer.metal offset:buffer.offs atIndex:idx];"
INVALIDATE = "    if ((unsigned)idx < 16) encoder->mp_resource[idx] = NULL;"
BIND = """    if ((unsigned)idx < 16) {
        const void * handle = (const void *)buffer.metal;
        if (handle && encoder->mp_resource[idx] == handle) {
            if (encoder->mp_offsets[idx] != buffer.offs) {
                [encoder->obj setBufferOffset:buffer.offs atIndex:idx];
                encoder->mp_offsets[idx] = buffer.offs;
            }
            return;
        }
        encoder->mp_resource[idx] = handle;
        encoder->mp_offsets[idx] = buffer.offs;
    }
"""


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = build_proof.patch_sources(raw, "control")
    if mode == "control":
        return src
    s = src[OBJC]
    if "calloc(1, sizeof(struct ggml_metal_encoder))" not in s or s.count("[encoder->obj setBuffer") != 1:
        raise ValueError("Unexpected binding lifetime")
    anchor = "struct ggml_metal_encoder {"
    s = replace_once(s, anchor, anchor + FIELDS)
    s = replace_once(s, BYTES, INVALIDATE + "\n" + BYTES)
    src[OBJC] = replace_once(s, FULL, BIND + FULL)
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
