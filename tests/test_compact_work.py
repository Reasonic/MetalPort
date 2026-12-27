"""Independently check narrow compact descriptors, panel offsets and scratch."""

from hashlib import sha256
import os
from pathlib import Path
import unittest

from validation.gguf import build_compact_work as trial


class CompactWork(unittest.TestCase):
    def test_scratch_and_weight_rows(self):
        # Two 64 x 32 FP16 slabs. Each is gate first, then up. Simulate
        # the two eight-half stores in each lane and the shared input slab.
        writes = []
        rows = set()
        for tid in range(128):
            for panel in range(2):
                col = panel * 32 + (tid % 64) // 2
                rows.add((tid // 64, col, tid % 2))
                pos = panel * 64 * 32 + (tid // 2) * 32 + (tid % 2) * 8
                for start in (pos, pos + 16):
                    writes.extend(range(start, start + 8))
            token = 2 * 64 * 32 + tid * 8
            writes.extend(range(token, token + 8))
        self.assertEqual(
            rows,
            {
                (op, col, half)
                for op in range(2)
                for col in range(64)
                for half in range(2)
            },
        )
        self.assertEqual(sorted(writes), list(range(5120)))
        self.assertLessEqual(len(writes) * 2, 16384)
        self.assertEqual(4 * 16 * 64 * 4, 16384)

    def test_store_and_gather(self):
        # Simulate an offset into a busy descriptor table. Include a repeated
        # assignment and a non-broadcast input, which must preserve its slot.
        offset = 73
        ids = [(i * 41) % 97 for i in range(offset + 64)]
        ids[offset + 1] = ids[offset]
        for count in (1, 2, 15, 16, 17, 31, 32):
            for inputs in (1, 2, 8):
                activations = []
                for tid in range(128):
                    entry = ids[offset + min(tid // 4, count - 1)]
                    activations.append(
                        (entry // 8, (entry % 8) % inputs, (tid % 4) * 8)
                    )
                for r in range(count):
                    entry = ids[offset + r]
                    expected = [
                        (entry // 8, entry % 8 % inputs, j) for j in range(0, 32, 8)
                    ]
                    self.assertEqual(activations[r * 4 : r * 4 + 4], expected)
            for width in (64, 192, 512):
                outputs = []
                for group in range(width // 32):
                    if group % 2:
                        continue
                    for tid in range(128):
                        for r in range(tid // 8, count, 16):
                            x = tid % 8 * 4
                            for panel in range(2):
                                index = (panel * 32 + r) * 64 + x
                                # An accumulator for rows 16..31 is only valid
                                # for counts > 16. Gate/up differ by 32 floats.
                                self.assertIn(
                                    index // 1024,
                                    (0, 2) if count <= 16 else (0, 1, 2, 3),
                                )
                                self.assertEqual(index // 64 % 32, r)
                                self.assertLess(index + 32 + 3, 4096)
                                outputs.append(
                                    (offset + r) * width + (group + panel) * 32 + x
                                )
                self.assertEqual(
                    sorted(outputs),
                    list(range(offset * width, (offset + count) * width, 4)),
                )

    def test_independent_scale_streams(self):
        low = [0x01234567, 0xFEDCBA98]
        high = [0xB190, 0x4E6F]
        scale = [0.125, -0.75]
        unpacked = [low.copy(), high.copy()]
        for group in range(8):
            for p in range(2):
                a, b = unpacked
                signed = ((a[p] & 15) | ((b[p] & 3) << 4)) - 32
                a[p] >>= 4
                b[p] >>= 2
                reference = (
                    ((low[p] >> (4 * group)) & 15)
                    + 16 * ((high[p] >> (2 * group)) & 3)
                    - 32
                )
                self.assertEqual(scale[p] * signed, scale[p] * reference)

    @unittest.skipUnless(os.getenv("MP_TEST_METAL_SRC"), "requires pinned b13044")
    def test_pinned_fallback_and_scope(self):
        raw = {}
        for name, digest in trial.HASHES.items():
            data = (Path(os.environ["MP_TEST_METAL_SRC"]) / name).read_bytes()
            self.assertEqual(sha256(data).hexdigest(), digest)
            raw[name] = data.decode()
        base = trial.build_proof.patch_sources(raw, "control")
        self.assertEqual(trial.patch_sources(raw, "control"), base)
        src = trial.patch_sources(raw, "compactTwin")
        self.assertEqual([k for k in base if src[k] != base[k]], [trial.MATMUL])
        shader = src[trial.MATMUL]
        start = shader.index(trial.GUARD)
        end = shader.index("\n" + trial.START, start) + 1
        body = shader[start:end]
        self.assertEqual(shader[:start] + shader[end:], base[trial.MATMUL])
        self.assertIn('name = next_down ? "kernel_mp_compact_glu"', src[trial.HOST])
        self.assertIn("args.ne0%64 == 0", body)
        self.assertIn("count > 0 && count <= 32", body)
        self.assertIn("if ((tgpig.y & 1u) != 0u) return;", body)
        self.assertIn("shmem + 2*64*32*sizeof(half)", body)
        self.assertEqual(body.count("const device float2x4"), 1)
        self.assertEqual(body.count("threadgroup_barrier("), 4)
        self.assertEqual(body.count("mm.run("), 4)
        self.assertIn("mm.run(a0, w_next, sum2);", body)
        self.assertIn("if (count > 16) mm.run(a1, w_next, sum3);", body)
        self.assertIn("panel*32*args.nb01", body)
        self.assertIn("result + (panel*32 + r)*64 + x", body)
        for line in (
            "const float2 v = d*float2(mp_iq4_pairs[codes[j]]);",
            "matmul2d_descriptor(16, 64, 32, false, true, false,",
            "const float4 value = (g / (1.0f + exp(-g))) * u;",
            "*(device half4 *)(y+x) = half4(value);",
        ):
            self.assertIn(line, body)
            self.assertIn(line, base[trial.MATMUL])

    def test_fail_closed(self):
        with self.assertRaises(ValueError):
            trial.patch_sources({}, "unknown")
        with self.assertRaises(ValueError):
            trial.twin("unexpected")
