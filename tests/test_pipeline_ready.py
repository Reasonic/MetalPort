"""Check exact pipeline publication without loading Metal or a model."""

from hashlib import sha256
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from validation.gguf import build_pipeline_ready as trial


class PipelineReady(unittest.TestCase):
    @unittest.skipUnless(shutil.which("clang"), "requires a C11 compiler")
    def test_publication_collision_and_lifetime(self):
        code = HARNESS.replace("@READY@", trial.READY).replace("@GET@", trial.GET)
        with tempfile.TemporaryDirectory() as td:
            binary = str(Path(td) / "ready")
            subprocess.run(
                [
                    "clang",
                    "-std=c11",
                    "-O2",
                    "-Wall",
                    "-Werror",
                    "-pthread",
                    "-x",
                    "c",
                    "-",
                    "-o",
                    binary,
                ],
                input=code.encode(),
                check=True,
            )
            subprocess.run([binary], check=True, timeout=15)

    @unittest.skipUnless(os.getenv("MP_TEST_METAL_SRC"), "requires pinned b13044")
    def test_control_and_publication_order(self):
        folder = Path(os.environ["MP_TEST_METAL_SRC"])
        raw = {}
        for name, digest in trial.HASHES.items():
            data = (folder / name).read_bytes()
            self.assertEqual(sha256(data).hexdigest(), digest)
            raw[name] = data.decode()
        base = trial.build_proof.patch_sources(raw, "control")
        self.assertEqual(base, trial.patch_sources(raw, "control"))
        with self.assertRaises(ValueError):
            trial.patch_sources(raw, "other")
        new = trial.patch_sources(raw, "pipelineReady")
        self.assertEqual([k for k in base if base[k] != new[k]], [trial.OBJC])
        src = new[trial.OBJC]
        self.assertEqual(src.count("mp_ready_init(res->mp_ready);"), 2)
        self.assertEqual(src.count("ggml_metal_pipelines_add("), 1)
        self.assertEqual(src.count("ggml_metal_pipelines_free("), 1)
        # There is one writer, under the original lock, after a locked recheck.
        a = src.index("ggml_metal_library_get_pipeline(")
        b = src.index("ggml_metal_library_compile_pipeline(", a)
        getter = src[a:b]
        baseline = base[trial.OBJC]
        old = baseline[
            baseline.index("ggml_metal_library_get_pipeline(") : baseline.index(
                "ggml_metal_library_compile_pipeline("
            )
        ]
        self.assertEqual(getter.replace(trial.GET, ""), old)
        cb = src[b:]
        start = cb.index("[lib->lock lock]")
        check = cb.index("ggml_metal_pipelines_get(lib->pipelines, name);")
        insert = cb.index("ggml_metal_pipelines_add(")
        publish = cb.index("mp_ready_publish_locked(")
        self.assertLess(start, check)
        self.assertLess(check, insert)
        self.assertLess(insert, publish)
        self.assertNotIn("[lib->lock unlock]", cb[insert:publish])
        self.assertIn("[lib->lock unlock]", cb[publish : publish + 145])
        if sys.platform == "darwin" and shutil.which("clang"):
            with tempfile.TemporaryDirectory() as td:
                for k in (
                    "ggml-metal-device.h",
                    "ggml-metal-fusion.h",
                    "ggml-metal-impl.h",
                ):
                    (Path(td) / k).write_text(new[k])
                subprocess.run(
                    [
                        "clang",
                        "-std=gnu11",
                        "-fsyntax-only",
                        "-DGGML_METAL_EMBED_LIBRARY=1",
                        "-I" + td,
                        "-I" + str(folder),
                        "-I" + str(folder.parent),
                        "-I" + str(folder.parent.parent / "include"),
                        "-x",
                        "objective-c",
                        "-",
                    ],
                    input=src.encode(),
                    check=True,
                )


HARNESS = r"""
#include <assert.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
struct fake_pipeline { unsigned tag; };
typedef struct fake_pipeline * ggml_metal_pipeline_t;
@READY@
struct fake_library {
    struct mp_ready_slot mp_ready[MP_READY_COUNT];
};
struct ggml_metal_pipeline_with_params {
    ggml_metal_pipeline_t pipeline;
    int nsg, nr0, nr1, smem, c4, cnt;
};
static struct ggml_metal_pipeline_with_params get(struct fake_library * lib, const char * name) {
@GET@
    return (struct ggml_metal_pipeline_with_params) { .nsg = -1 };
}

enum { N = 1024 };
static struct fake_library lib;
static struct fake_pipeline objects[N];
static char names[N][64];
static atomic_int waiting;
static atomic_bool done;

static void * reader(void * ignored) {
    atomic_fetch_add(&waiting, 1);
    do {
        for (unsigned i = 0; i < N; ++i) {
            struct ggml_metal_pipeline_with_params r = get(&lib, names[i]);
            if (r.pipeline) {
                assert(r.pipeline == objects+i && r.pipeline->tag == 73+i);
                assert(!(r.nsg || r.nr0 || r.nr1 || r.smem || r.c4 || r.cnt));
            } else {
                assert(r.nsg == -1);
            }
        }
    } while (!atomic_load(&done));
    return NULL;
}

int main(void) {
    mp_ready_init(lib.mp_ready);
    for (unsigned i = 0; i < N; ++i) {
        snprintf(names[i], sizeof names[i], "kernel_q5_k_test_%u", i);
        assert(!get(&lib, names[i]).pipeline);
    }
    pthread_t readers[4];
    for (int i = 0; i < 4; ++i) assert(!pthread_create(readers+i, NULL, reader, NULL));
    while (atomic_load(&waiting) < 4) {}
    unsigned expected[MP_READY_COUNT] = {0};
    for (unsigned i = 0; i < N; ++i) {
        objects[i].tag = 73+i;
        size_t slot = mp_ready_find(lib.mp_ready, names[i]) - lib.mp_ready;
        assert(slot < MP_READY_COUNT);
        if (!expected[slot]) expected[slot] = i+1;
        char local[64];
        strcpy(local, names[i]);
        mp_ready_publish_locked(lib.mp_ready, local, objects+i);
        memset(local, 0, sizeof local);
    }
    atomic_store(&done, 1);
    for (int i = 0; i < 4; ++i) assert(!pthread_join(readers[i], NULL));
    unsigned hits = 0;
    for (unsigned i = 0; i < N; ++i) {
        size_t slot = mp_ready_find(lib.mp_ready, names[i]) - lib.mp_ready;
        ggml_metal_pipeline_t p = get(&lib, names[i]).pipeline;
        if (expected[slot] == i+1) {
            assert(p == objects+i);
            ++hits;
        } else {
            assert(!p);
        }
    }
    assert(hits && hits < N);
    struct fake_library other;
    mp_ready_init(other.mp_ready);
    assert(!get(&other, names[0]).pipeline);
    mp_ready_publish_locked(other.mp_ready, names[0], NULL);
    assert(!get(&other, names[0]).pipeline);
    mp_ready_publish_locked(other.mp_ready, names[0], objects+1);
    assert(get(&other, names[0]).pipeline == objects+1);
    assert(get(&lib, names[0]).pipeline == objects);
    // Cover all four residual-byte counts and reject names too long to copy.
    for (unsigned len=0; len <= 256; ++len) {
        mp_ready_init(other.mp_ready);
        char name[257];
        memset(name, 'k', len);
        name[len] = 0;
        mp_ready_publish_locked(other.mp_ready, name, objects);
        assert(get(&other, name).pipeline == (len < 128 ? objects : NULL));
    }
}
"""
