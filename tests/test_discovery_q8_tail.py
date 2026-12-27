import hashlib
import os
from pathlib import Path
import unittest

from validation.gguf import build_discovery_q8_tail as trial


class Q8Panel(unittest.TestCase):
    def test_panel_coverage(self):
        for m in (64, 65, 80, 81, 128, 260, 513, 528, 529, 768):
            for n in (256, 511, 512, 2044, 2048):
                mt, nt = (m + 63) // 64, (n + 127) // 128
                tails = []
                for slot in range(mt * nt):
                    a, b = (
                        (slot % mt, slot // mt)
                        if m >= 512 and n >= 512
                        else divmod(slot, nt)
                    )
                    ra, rb = a * 64, b * 128
                    live = m - ra
                    if live > 16:
                        continue
                    tails.append(rb)
                    # Ordered 16-code halves in each 32-K block, with no
                    # decode or global access for the padding.
                    read = [(ra + i // 2, i % 2) for i in range(128) if i // 2 < live]
                    self.assertEqual(
                        read, [(r, j) for r in range(ra, m) for j in (0, 1)]
                    )
                    self.assertLessEqual(len(read), 32)
                    for im in (0, 2):
                        base = im * n * m + rb * m + ra
                        last = base + (min(128, n - rb) - 1) * m + live - 1
                        self.assertEqual(last, im * n * m + min(rb + 128, n) * m - 1)
                self.assertEqual(
                    sorted(tails), list(range(0, n, 128)) if 0 < m % 64 <= 16 else []
                )

    @unittest.skipUnless(os.getenv("MP_TEST_METAL_SRC"), "requires b13044")
    def test_pinned(self):
        raw = {}
        for name, digest in trial.HASHES.items():
            data = (Path(os.environ["MP_TEST_METAL_SRC"]) / name).read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), digest)
            raw[name] = data.decode()
        base = trial.patch_sources(raw, "control")
        self.assertEqual(
            base, trial.build_long_gate.patch_sources(raw, "longGateLaunch")
        )
        src = trial.patch_sources(raw, "q8TailPanel")
        self.assertEqual([k for k in src if src[k] != base[k]], [trial.MATMUL])
        shader = src[trial.MATMUL]
        self.assertEqual(shader.replace(trial.PANEL, ""), base[trial.MATMUL])
        self.assertIn("#define N_MM_BLOCK_X 4", src["ggml-metal-impl.h"])
        self.assertLess(shader.index("ra = (slot % mt)"), shader.index(trial.PANEL))
        for key in (
            "M-ra <= 16",
            "K % 32 == 0",
            "int(tiitg/2) < valid",
            "dequantize_q8_0(row + k/32",
            "if (tiitg < 32)",
            "k += 32",
            "valid, min(NRB, N-rb)",
            "tail_sum.store(destination)",
        ):
            self.assertIn(key, trial.PANEL)
        self.assertEqual(trial.PANEL.count("threadgroup_barrier("), 2)
