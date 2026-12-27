"""The stack must contain each piece unchanged, on top of compactReplay."""
from hashlib import sha256
import os
from pathlib import Path
import unittest

from validation.gguf import build_exact_stack as stack


class ExactStackTest(unittest.TestCase):
    def test_reject_unknown(self):
        with self.assertRaises(ValueError):
            stack.patch_sources({}, "control")

    @unittest.skipUnless(os.getenv("MP_TEST_METAL_SRC"), "requires pinned b13044 source")
    def test_sources(self):
        root = Path(os.environ["MP_TEST_METAL_SRC"])
        raw = {}
        for name, expected in stack.HASHES.items():
            data = (root / name).read_bytes()
            self.assertEqual(sha256(data).hexdigest(), expected)
            raw[name] = data.decode()
        base = stack.parent.patch_sources(raw, "compactReplay")
        src = stack.patch_sources(raw, "exactStack")
        self.assertEqual({k for k in src if src[k] != base[k]},
                         {stack.HEADER, stack.TABLE, stack.HOST, stack.MV, stack.NORM})
        self.assertEqual(src[stack.MV], base[stack.MV] + stack.gate.kernel(base[stack.MV]))
        self.assertEqual(src[stack.NORM], base[stack.NORM] + stack.sigmoid.SHADER + stack.stream.SHADER)
        host, table, header = src[stack.HOST], src[stack.TABLE], src[stack.HEADER]
        for piece in (stack.gate.ENCODE, stack.sigmoid.LAUNCH, stack.stream.ENCODE):
            self.assertEqual(host.count(piece), 1)
            host = host.replace(piece, "")
        self.assertEqual(host, base[stack.HOST])
        for piece in (stack.gate.PATTERN, stack.sigmoid.PATTERN, stack.stream.PATTERN,
                      stack.sigmoid.CHECK, stack.stream.CHECK, stack.gate.verifier_check(base[stack.TABLE])):
            self.assertEqual(table.count(piece), 1)
            table = table.replace(piece, "")
        self.assertEqual(table, base[stack.TABLE])
        for name in ("VERIFY_GATE", "STRIDED_SIGMOID", "STREAM_FOLD"):
            self.assertEqual(header.count(f"GGML_METAL_FUSION_MP_{name},"), 1)
        traced = stack.patch_sources(raw, "exactStackAudit")
        self.assertEqual({k for k in src if src[k] != traced[k]}, {stack.HOST})
        self.assertNotIn("MPTRACE FUSION", src[stack.HOST])


if __name__ == "__main__":
    unittest.main()
