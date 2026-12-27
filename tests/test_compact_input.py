from pathlib import Path
import os
import hashlib
import shutil
import subprocess
import tempfile
import unittest
from validation.gguf import build_compact_input as m


class CompactInputTest(unittest.TestCase):
    @unittest.skipUnless(shutil.which("clang++"), "needs a CPU C++ compiler")
    def test_generated_scratch_bounds(self):
        # Exercise the actual host condition, including unsigned underflow
        # cases, without initializing Metal or allocating a full prompt.
        start = m.STAGE.index("if (desc <= room")
        end = m.STAGE.index("{", start)
        code = """
        #include <cstddef>
        #include <cassert>
        bool allowed(size_t room, size_t desc, size_t ids_size, size_t bytes) {
        """ + m.STAGE[start:end] + """
            return true;
            return false;
        }
        int main() {
            constexpr size_t r = 1024;
            assert(allowed(r,256,256,512));
            assert(!allowed(r,257,256,512));
            assert(!allowed(r,256,257,512));
            assert(!allowed(r,1025,0,256));
            assert(!allowed(r,0,size_t(-1),256));
            assert(!allowed(r,0,0,0));
            assert(!allowed(r,0,0,255));
            assert(!allowed(r+1,0,0,256));
            for (size_t n : {2044u,2048u}) {
                size_t count=n*8;
                const size_t tiles=(count+31)/32+256-1;
                assert(allowed(count*512*2,4+12*tiles,(count+256)*4,n*2048*2));
            }
        }
        """
        with tempfile.TemporaryDirectory() as temp:
            exe = Path(temp) / "bounds"
            subprocess.run(["clang++", "-std=c++17", "-include", "initializer_list",
                            "-x", "c++", "-", "-o", str(exe)], input=code.encode(), check=True)
            subprocess.run([exe], check=True)

    def test_room(self):
        for n in (2044, 2048):
            room = n*8*512*2
            data = n*2048*2
            slots = n*8
            tiles = min(slots, (slots+31)//32 + min(256, slots) - 1)
            free = room - data - 4*(slots+256) - 4*(1+3*tiles)
            self.assertEqual(free, {2044: 8296596, 2048: 8312840}[n])
            self.assertEqual(data//256*32*4, n*2048)
            self.assertEqual((room*2-data)%16, 0)

    @unittest.skipUnless(os.getenv("MP_TEST_METAL_SRC"), "requires pinned b13044")
    def test_pinned(self):
        raw = {}
        for name, sha in m.HASHES.items():
            data = (Path(os.environ["MP_TEST_METAL_SRC"]) / name).read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), sha)
            raw[name] = data.decode()
        a, b = [m.patch_sources(raw, mode) for mode in m.MODES]
        self.assertEqual({k for k in a if a[k] != b[k]}, {m.HOST, m.MATMUL})
        self.assertIn("bytes <= room-desc-ids_size", b[m.HOST])
        self.assertIn("const device half * act[2]", b[m.MATMUL])
        self.assertIn("kernel void kernel_mp_compact_glu(", b[m.MATMUL])
        self.assertEqual(b[m.MATMUL].count("kernel void kernel_mp_stage("), 1)
