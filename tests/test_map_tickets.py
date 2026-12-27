import os
import subprocess
import unittest
from pathlib import Path

from validation.gguf import build_map_tickets as trial


class TicketRepair(unittest.TestCase):
    @unittest.skipUnless(os.getenv("MP_TEST_METAL_SRC"), "requires pinned source")
    def test_pragma(self):
        path = Path(os.environ["MP_TEST_METAL_SRC"])
        raw = {name: (path / name).read_text() for name in trial.HASHES}
        old = trial.original.patch_sources(raw, "mapOnce")
        new = trial.patch_sources(raw, "mapTickets")
        key = trial.original.MAP
        self.assertEqual(new[key].replace("#pragma unroll\n    for (uint i = 0; i < 64;",
                                          "#pragma unroll full\n    for (uint i = 0; i < 64;"), old[key])
        self.assertEqual({k for k in new if old[k] != new[k]}, {key, trial.DEVICE})
        section = new[key].split("kernel void kernel_mp_map_once(")[1].split("template<short ne20>")[0]
        pragmas = [line.strip() for line in section.splitlines() if "#pragma" in line]
        self.assertEqual(len(pragmas), 2)
        for p in pragmas:
            subprocess.run(["clang++", "-fsyntax-only", "-x", "c++", "-"],
                           input=f"void f(){{\n{p}\nfor(int i=0;i<64;i++){{}}}}", text=True, check=True)
        self.assertEqual(trial.patch_sources(raw, "control"), trial.original.patch_sources(raw, "control"))
