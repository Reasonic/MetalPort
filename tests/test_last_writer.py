import hashlib
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from validation.gguf import build_last_writer as proof


class WritersTest(unittest.TestCase):
    def test_access(self):
        code = """
#include <cstdlib>
#include <cassert>
#include <vector>
enum kind { MEM_RANGE_TYPE_SRC, MEM_RANGE_TYPE_DST };
struct entry {size_t pb,p0,p1; kind pt; size_t prev_writer=0;};
struct state {std::vector<entry> ranges; size_t writers=0; int debug=0;};
void add(state *mrs, entry mr) {
""" + proof.LINK + """
    mrs->ranges.push_back(mr);
}
bool ref(state *mrs,entry mr) {
    for(auto x:mrs->ranges) {
        if(mr.pb!=x.pb || (mr.pt==MEM_RANGE_TYPE_SRC && x.pt==MEM_RANGE_TYPE_SRC)) continue;
        if(mr.p0<x.p1 && mr.p1>=x.p0) return false;
    }
    return true;
}
bool check(state *mrs,entry mr) {
""" + proof.CHECK + """
    return ref(mrs,mr);
}
int main(){
    state s;
    srand(613);
    for(int i=0;i<60000;++i){
        if(i%513==0){s.ranges.clear();s.writers=0;}
        size_t start=rand()%128;
        entry mr={size_t(rand()%9),start,start+rand()%9,rand()%4?MEM_RANGE_TYPE_SRC:MEM_RANGE_TYPE_DST};
        assert(check(&s,mr)==ref(&s,mr));
        add(&s,mr);
    }
}
"""
        with tempfile.TemporaryDirectory() as d:
            exe = str(Path(d)/"test")
            subprocess.run(["clang++","-O2","-std=c++17","-x","c++","-","-o",exe],input=code,text=True,check=True)
            subprocess.run([exe],check=True)

    @unittest.skipUnless(os.getenv("MP_TEST_METAL_SRC"), "requires pinned b13044")
    def test_pinned(self):
        root = Path(os.environ["MP_TEST_METAL_SRC"])
        raw = {}
        for k, h in proof.HASHES.items():
            data = (root/k).read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), h)
            raw[k] = data.decode()
        src = proof.patch_sources(raw,"lastWriter")
        self.assertEqual(src[proof.COMMON].count("mrs->writers = 0;"), 1)
        subprocess.run(["clang++","-std=c++17","-fsyntax-only","-I"+str(root),"-I"+str(root.parent),
                        "-I"+str(root.parent.parent/"include"),"-x","c++","-"],
                       input=src[proof.COMMON],text=True,check=True)
