import hashlib
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from validation.gguf import build_buffer_offsets as proof


class BufferOffsetsTest(unittest.TestCase):
    def test_binding(self):
        src = """
#include <cassert>
#include <cstddef>
struct encoder_t {
""" + proof.FIELDS + """
    const void * resources[32];
    size_t offsets[32];
    int calls, changes;
};
struct binding { const void *metal; size_t offs; };
void bind(encoder_t *encoder, binding buffer, int idx) {
""" + proof.BIND.replace("[encoder->obj setBufferOffset:buffer.offs atIndex:idx];",
                          "encoder->offsets[idx] = buffer.offs; ++encoder->changes;") + """
    ++encoder->calls;
    encoder->resources[idx] = buffer.metal;
    encoder->offsets[idx] = buffer.offs;
}
void bytes(encoder_t *encoder, int idx) {
""" + proof.INVALIDATE + """
    encoder->resources[idx] = nullptr;
}
int main() {
    encoder_t a={},b={};
    for(int i=0;i<32;++i){
        for(int j=0;j<5;++j) {
            size_t off=(size_t(1)<<35)+64*(j/2);
            bind(&a,{&a,off},i);
            assert(a.resources[i]==&a && a.offsets[i]==off);
        }
        bytes(&a,i);
        bind(&a,{&a,0},i);
        assert(a.resources[i]==&a && a.offsets[i]==0);
        bind(&b,{&a,0},i);
        bind(&a,{&b,0},i);
        assert(a.resources[i]==&b && b.resources[i]==&a);
        bind(&a,{nullptr,0},i);
        assert(!a.resources[i]);
    }
    assert(a.calls==16*4+16*8 && b.calls==32 && a.changes==32);
}
"""
        with tempfile.TemporaryDirectory() as d:
            exe = str(Path(d)/"test")
            subprocess.run(["clang++","-std=c++17","-x","c++","-","-o",exe],input=src,text=True,check=True)
            subprocess.run([exe],check=True)

    @unittest.skipUnless(os.getenv("MP_TEST_METAL_SRC"), "requires b13044")
    def test_pinned(self):
        root = Path(os.environ["MP_TEST_METAL_SRC"])
        raw = {}
        for k, h in proof.HASHES.items():
            data = (root/k).read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), h)
            raw[k] = data.decode()
        base = proof.patch_sources(raw, "control")
        src = proof.patch_sources(raw, "bufferOffsets")
        self.assertEqual([k for k in base if src[k]!=base[k]], [proof.OBJC])
        with tempfile.TemporaryDirectory() as d:
            for k in src:
                if k.endswith(".h") and "/" not in k:
                    (Path(d)/k).write_text(src[k])
            subprocess.run(["clang","-std=gnu11","-fsyntax-only","-DGGML_METAL_EMBED_LIBRARY=1",
                            "-I"+d,"-I"+str(root),"-I"+str(root.parent),"-I"+str(root.parent.parent/"include"),
                            "-x","objective-c","-"], input=src[proof.OBJC].encode(), check=True)
