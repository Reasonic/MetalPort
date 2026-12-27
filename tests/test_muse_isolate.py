import os
import unittest
from pathlib import Path
from hashlib import sha256
from validation.gguf import muse_isolate as isolate

class MuseLayoutTest(unittest.TestCase):
    def test_unknown_mode(self):
        with self.assertRaises(ValueError):
            isolate.patch_sources({},"disabled")

    @unittest.skipUnless(os.getenv("MP_TEST_METAL_SRC"), "requires pinned sources")
    def test_scheduling_only(self):
        original={}
        for k,expected in isolate.submit.HASHES.items():
            data=(Path(os.environ["MP_TEST_METAL_SRC"])/k).read_bytes()
            self.assertEqual(sha256(data).hexdigest(), expected)
            original[k]=data.decode()
        changed=isolate.patch_sources(original,isolate.NAME)
        self.assertEqual([k for k in original if original[k]!=changed[k]],
                         [isolate.submit.CONTEXT])
        c=changed[isolate.submit.CONTEXT]
        self.assertIn("i0==0 ? 48 : 256",c)
        self.assertEqual(c.count("ggml_metal_fusion_max("),
                         original[isolate.submit.CONTEXT].count("ggml_metal_fusion_max("))
