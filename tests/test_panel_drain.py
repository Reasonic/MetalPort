"""Scratch ownership and scatter coverage for the compact two-pass drain."""

from hashlib import sha256
import os
from pathlib import Path
import unittest

from validation.gguf import build_panel_drain as trial


def kernel(shader, name):
    start = shader.index(f"kernel void {name}(")
    return shader[start : shader.index("\n}", start)]


def simulate(count, width, first, ids, offset, slots, stride, gate):
    # Tag each FP32 accumulator element by its original coordinate. Poison
    # unwritten scratch each pass, catching stale reads of the second slot.
    out = {}
    lanes = 8 if gate else 16
    for panel in range(0, count, 32):
        scratch = [None] * (8192 // 4)
        for bank in (0, 1):
            if count <= panel + bank * 16:
                continue
            for r in range(bank * 16, bank * 16 + 16):
                for x in range(64):
                    scratch[r * 64 + x] = (panel + r, x)
        for tid in range(128):
            x = tid % lanes * 4
            for r in range(panel + tid // lanes, min(count, panel + 32), 128 // lanes):
                if gate:
                    row = offset + r
                else:
                    entry = ids[offset + r]
                    row = (entry // slots) * stride + entry % slots
                pos = (r - panel) * 64
                for j in range(x, min(x + 4, width - first)):
                    dst = row * width + first + j
                    if dst in out:
                        raise AssertionError("duplicate store")
                    out[dst] = (
                        (scratch[pos + j], scratch[pos + j + 32])
                        if gate
                        else scratch[pos + j]
                    )
    return out


class PanelDrain(unittest.TestCase):
    def test_gate_and_down(self):
        for count in range(1, 65):
            offset = 71
            # Last panel of 2044 or 2048 tokens, with two selected slots per
            # token and a deliberately different output pitch.
            tokens = 2044 if count % 2 else 2048
            slots = 8
            ids = [None] * offset + [
                (tokens - 1 - i // 2) * 8 + (i % 2) * 3 for i in range(count)
            ]
            got = simulate(count, 512, 480, ids, offset, slots, slots, True)
            self.assertEqual(
                got,
                {
                    (offset + r) * 512 + 480 + j: ((r, j), (r, j + 32))
                    for r in range(count)
                    for j in range(32)
                },
            )
            for width in (2048, 2049, 2050, 2051, 2052, 2111):
                first = (width - 1) // 64 * 64
                pitch = 8 if width == 2048 else 13
                got = simulate(count, width, first, ids, offset, slots, pitch, False)
                expected = {}
                for r in range(count):
                    row = (tokens - 1 - r // 2) * pitch + (r % 2) * 3
                    for j in range(width - first):
                        expected[row * width + first + j] = (r, j)
                self.assertEqual(got, expected)

    def test_tail_slots_and_large_offsets(self):
        for width in (1, 2, 3, 4, 5, 31, 32, 61, 62, 63, 64):
            ids = [(2**27 - 1) * 8 + i % 8 - 8 * (i // 8) for i in range(64)]
            got = simulate(64, width, 0, ids, 0, 8, 8, False)
            self.assertEqual(
                got,
                {ids[r] * width + j: (r, j) for r in range(64) for j in range(width)},
            )
        self.assertEqual(simulate(0, 64, 0, [], 0, 8, 8, False), {})

    def test_main_loop_scratch(self):
        # All addresses are FP16 elements before the final K-consumer barrier.
        for gate in (True, False):
            writes = []
            for tid in range(128):
                if gate:
                    base = (tid // 2) * 32 + (tid % 2) * 8
                    for j in (0, 16):
                        writes.extend(range(base + j, base + j + 8))
                else:
                    writes.extend(range(16 * tid, 16 * tid + 16))
                for bank in (0, 1):
                    base = 64 * 32 + bank * 32 * 32 + 8 * tid
                    writes.extend(range(base, base + 8))
            self.assertEqual(sorted(writes), list(range(8192 // 2)))

    @unittest.skipUnless(os.getenv("MP_TEST_METAL_SRC"), "requires pinned b13044")
    def test_pinned(self):
        raw = {}
        for name, digest in trial.HASHES.items():
            data = (Path(os.environ["MP_TEST_METAL_SRC"]) / name).read_bytes()
            self.assertEqual(sha256(data).hexdigest(), digest)
            raw[name] = data.decode()
        base = trial.build_proof.patch_sources(raw, "control")
        self.assertEqual(trial.patch_sources(raw, "control"), base)
        src = trial.patch_sources(raw, "panelDrain")
        self.assertEqual(
            {k for k in base if src[k] != base[k]}, {trial.MATMUL, trial.HOST}
        )
        host = src[trial.HOST]
        self.assertEqual(
            host.replace(trial.REDUCED, trial.ALLOCATION), base[trial.HOST]
        )
        self.assertIn("next_down ? 32*64*sizeof(float)", host)
        self.assertIn("wide ? 64*64*sizeof(float) : pipeline.smem", host)
        self.assertIn("max_theadgroup_memory_size >= 16384", host)
        self.assertIn(
            "ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);", host
        )
        self.assertIn(
            "ggml_metal_encoder_set_threadgroup_memory_size(enc,smem,0);", host
        )
        shader = src[trial.MATMUL]
        for name in (trial.GATE, trial.DOWN):
            old = kernel(base[trial.MATMUL], name)
            new = kernel(shader, name)
            split = "auto out1 = OutputTile(result + 16*64, out_shape);"
            self.assertEqual(old.split(split)[0], new.split(split)[0])
            tail = new.split(split)[1]
            self.assertNotIn("out2", tail)
            self.assertNotIn("out3", tail)
            self.assertEqual(tail.count(trial.BARRIER), 3)
            ordered = [
                "sum0.store(out0);",
                "if (count > 16) sum1.store(out1);",
                trial.BARRIER,
                "min(count, 32u)",
                "if (count > 32) {",
                trial.BARRIER,
                "sum2.store(out0);",
                "if (count > 48) sum3.store(out1);",
                trial.BARRIER,
                "uint r = 32u + tiitg/",
                "result + (r-32u)*64 + x",
            ]
            cursor = 0
            for marker in ordered:
                cursor = tail.index(marker, cursor) + len(marker)
            if name == trial.GATE:
                self.assertEqual(tail.count("ulong(offset+r)*args.ne0 + first"), 2)
                self.assertEqual(tail.count("(g / (1.0f + exp(-g))) * u"), 2)
            else:
                self.assertEqual(tail.count("ids[offset + r]"), 2)
                self.assertIn("result[(r-32u)*64 + j]", tail)
            shader = shader.replace(new, old)
            with self.assertRaises(ValueError):
                trial.drain(old.replace("auto out3 =", "auto mismatch =") + "\n}", name)
        self.assertEqual(shader, base[trial.MATMUL])

    def test_reject_unknown(self):
        with self.assertRaises(ValueError):
            trial.patch_sources({}, "bad")
        with self.assertRaises(ValueError):
            trial.drain("", "kernel_mp_expert_pair")
