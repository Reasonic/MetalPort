import hashlib
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from validation.gguf import build_boundary_proof as trial


class BoundaryProofTest(unittest.TestCase):
    def test_greedy_equivalence(self):
        c = """
#include <assert.h>
#include <stdbool.h>
#include <stdlib.h>
#define GGML_METAL_FUSION_MAX 16
struct ggml_cgraph { int n_nodes; int steps[900]; };
static int ggml_metal_fusion_max(const struct ggml_cgraph *g, int i) {
    assert(i>=0 && i<g->n_nodes);
    return g->steps[i];
}
""" + trial.FUNCTION + """
int main(void){
    struct ggml_cgraph g = {0};
    int fallback=0, proved=0;
    srand(730);
    for(int i=0;i<20000;i++){
        g.n_nodes=1+rand()%900;
        for(int j=0;j<g.n_nodes;j++){
            int step=i%4==0?1:i%4==1?16:1+rand()%16;
            g.steps[j]=step>g.n_nodes-j?g.n_nodes-j:step;
        }
        int start=rand()%g.n_nodes;
        int end=start+1+rand()%256;
        if(end>g.n_nodes) end=g.n_nodes;
        int ref=start;
        while(ref<end) ref+=ggml_metal_fusion_max(&g,ref);
        int k=mp_boundary_exit(&g,start,end);
        if(end<g.n_nodes && end-start>32) {
            if(k==start) fallback++; else proved++;
        }
        while(k<end) k+=ggml_metal_fusion_max(&g,k);
        assert(k==ref);
    }
    assert(proved && fallback);
}
"""
        with tempfile.TemporaryDirectory() as d:
            exe = str(Path(d)/"test")
            subprocess.run(["clang", "-std=c11", "-x", "c", "-", "-o", exe],
                           input=c, text=True, check=True)
            subprocess.run([exe], check=True)

    @unittest.skipUnless(os.getenv("MP_TEST_METAL_SRC"), "requires pinned b13044")
    def test_pinned(self):
        raw = {}
        for k, h in trial.HASHES.items():
            data = (Path(os.environ["MP_TEST_METAL_SRC"])/k).read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), h)
            raw[k] = data.decode()
        src = trial.patch_sources(raw, "boundaryProof")
        k = trial.CONTEXT
        src[k] = src[k].replace(trial.FUNCTION, "").replace(trial.INIT, trial.ANCHOR)
        self.assertEqual(src, trial.patch_sources(raw, "control"))
