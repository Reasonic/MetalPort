"""Checked Triton constexpr arithmetic and launch defaults."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from metalport.compiler import compile_triton
from metalport.runtime import Unsupported

SOURCE = """import triton
import triton.language as tl
SCALE = tl.constexpr(2 * (1 + 3))

@triton.jit
def affine(x, out, n, BLOCK: tl.constexpr = 1 << 7, BASE: tl.constexpr = -0.25):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    y = tl.load(x + i, mask=i < n, other=0.0)
    tl.store(out + i, y * SCALE + BASE, mask=i < n)
"""


class Constants(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "example.py"

    def test_launch_request(self):
        self.path.write_text(SOURCE)
        op = compile_triton(self.path, "affine", command=["unused"])
        with patch("metalport.compiler.jit._specialize") as specialize:
            op.prepare((1,), (1, 2, 3), {})
            data = json.loads(specialize.call_args.args[1])
            self.assertEqual(data["constants"], {"BLOCK": 128, "BASE": -0.25})
            self.assertIn("SCALE = tl.constexpr(8)", data["source"])
            op.prepare((1,), (1, 2, 3), {"BLOCK": 32})
            self.assertEqual(json.loads(specialize.call_args.args[1])["constants"]["BLOCK"], 32)

    def test_unsupported_expressions(self):
        for value in ("1 << 123", "9**99", "1/0", "(-3)**0.5", "1e309", "f()", "obj.value",
                      "True+1", "(1,2)", "2**63*8", "1.5 & 3", "x[0]"):
            for key in ("1 << 7", "2 * (1 + 3)"):
                with self.subTest(value=value, key=key), self.assertRaises(Unsupported):
                    self.path.write_text(SOURCE.replace(key, value))
                    compile_triton(self.path, "affine", command=["unused"])
