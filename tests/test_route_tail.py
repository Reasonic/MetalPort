"""Validate compact activation and metadata separation before GPU tests."""

from hashlib import sha256
import os
from pathlib import Path
import unittest

from validation.gguf import build_route_tail as tail


class RouteTailTest(unittest.TestCase):
    def test_capacity(self):
        for tokens in (256, 512, 2047, 2048, 4096):
            for slots in (1, 4, 8):
                rows = tokens * slots
                for width in (512, 768, 2048):
                    reserved = 4 * rows * width
                    room = reserved // 2
                    self.assertEqual(room % 16, 0)
                    for used in (0, 1, rows - 1, rows):
                        self.assertLessEqual(used * width * 2, room)
                    for desc, ids in ((64, 4 * rows), (room, 0), (room, 4), (room + 4, 0)):
                        fits = desc <= room and ids <= room - desc
                        self.assertEqual(fits, room + desc + ids <= reserved)

    def test_bad_mode(self):
        with self.assertRaises(ValueError):
            tail.patch_sources({}, "unguarded")
        with self.assertRaises(ValueError):
            tail.apply({tail.TABLE: ""}, "routetail")

    @unittest.skipUnless(os.getenv("MP_TEST_METAL_SRC"), "requires pinned b13044 sources")
    def test_host_checks_and_lifetimes(self):
        folder = Path(os.environ["MP_TEST_METAL_SRC"])
        raw = {}
        for name, digest in tail.HASHES.items():
            data = (folder / name).read_bytes()
            self.assertEqual(sha256(data).hexdigest(), digest)
            raw[name] = data.decode()
        baseline = tail.compact(raw, "compact16")
        with self.assertRaises(ValueError):
            tail.apply(tail.compact(raw, "compact"), "routetail")
        for mode in tail.MODES[1:]:
            result = tail.patch_sources(raw, mode)
            self.assertEqual({k for k in raw if result[k] != baseline[k]}, {tail.HOST, tail.TABLE})
            table, host = result[tail.TABLE], result[tail.HOST]
            for check in ("mp_overlaps(down, ids)", "mp_overlaps(glu, down)", "mp_overlaps(w, glu)",
                          "mp_overlaps(w, down)", "glu->view_src", "glu->ne[0]!=w->ne[0]"):
                self.assertIn(check, table)
            self.assertIn("ids_size <= room - desc", host)
            self.assertIn("bid_tpe.offs += room;", host)
            self.assertEqual("mp_overlaps(down, gate->src[1])" in table, mode == "routetail")
            if mode == "routelate":
                part = host[host.index("ggml_tensor * next_down"):host.index("MP_COMPACT %")]
                indices = [part.index(anchor) for anchor in (
                    "if (!next_down) {", "kernel_mp_compact_glu", "if (next_down) {",
                    "if (next_down) {\n                    ggml_metal_op_concurrency_reset(ctx);",
                    "kernel_mp_compact_down")]
                self.assertEqual(indices, sorted(indices))
                self.assertIn("get_pipeline_mul_mm_id_zero", part[indices[3]:indices[-1]])
                self.assertEqual(part.count("get_pipeline_mul_mm_id_zero"), 2)
