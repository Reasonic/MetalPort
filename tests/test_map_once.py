"""CPU tests for atomic-rank reuse in the compact prompt map."""

from hashlib import sha256
import os
from pathlib import Path
import random
import unittest

from validation.gguf import build_map_once as trial


def eligible(experts, slots, tokens):
    return (
        0 < experts <= 1024
        and slots > 0
        and experts % slots == 0
        and tokens >= 256
        and tokens * slots <= min(65535, experts * 64)
    )


class MapOnce(unittest.TestCase):
    def exercise(self, experts, slots, tokens, kind):
        self.assertTrue(eligible(experts, slots, tokens))
        rng = random.Random(77)
        stride = slots + 3
        data = [-2] * (tokens * stride)
        expected = [[] for _ in range(experts)]
        for row in range(tokens * slots):
            token, slot = divmod(row, slots)
            expert = {
                "missing": -1,
                "hot": experts - 1,
                "uniform": row % experts,
                "mixed": rng.choice((-1, 0, 0, experts, rng.randrange(experts))),
            }[kind]
            data[token * stride + slot] = expert
            if 0 <= expert < experts:
                expected[expert].append(row)

        # Model an arbitrary interleaving of atomic updates across expert lanes.
        counts = [0] * experts
        tickets = {}
        for i in range(64):
            order = list(range(experts))
            rng.shuffle(order)
            for lane in order:
                token = lane // slots + i * (experts // slots)
                if token >= tokens:
                    continue
                expert = data[token * stride + lane % slots]
                if 0 <= expert < experts:
                    tickets[lane, i] = (expert << 16) | counts[expert]
                    counts[expert] += 1
        start = tile = 0
        bases = []
        for n in counts:
            bases.append((tile << 16) | start)
            start += n
            tile += (n + 63) // 64
        self.assertEqual(start, sum(map(len, expected)))
        self.assertLessEqual(
            tile,
            min(
                tokens * slots,
                (tokens * slots + 31) // 32 + min(tokens * slots, experts) - 1,
            ),
        )
        entries = [None] * start
        descriptors = [None] * tile
        for lane, n in enumerate(counts):
            first = bases[lane] & 65535
            for i in range((n + 63) // 64):
                descriptors[(bases[lane] >> 16) + i] = (
                    lane,
                    first + i * 64,
                    min(64, n - i * 64),
                )
        for (lane, i), ticket in reversed(list(tickets.items())):
            self.assertNotEqual(ticket, 0xFFFFFFFF)
            dst = (bases[ticket >> 16] & 65535) + (ticket & 65535)
            self.assertIsNone(entries[dst])
            entries[dst] = lane + i * experts
        reconstructed = [[] for _ in range(experts)]
        offset = 0
        for owner, first, n in descriptors:
            self.assertEqual(first, offset)
            self.assertTrue(1 <= n <= 64)
            reconstructed[owner].extend(entries[first : first + n])
            offset += n
        self.assertEqual(offset, start)
        # Route order is private. Original token/slot identities, including
        # duplicate expert selections, must survive the final scatter exactly.
        self.assertEqual([sorted(group) for group in reconstructed], expected)

    def test_route_membership(self):
        for kind in ("uniform", "hot", "missing", "mixed"):
            self.exercise(256, 8, 2048, kind)
            self.exercise(256, 8, 2044, kind)
        self.exercise(128, 4, 513, "mixed")
        self.exercise(1024, 1, 65535, "hot")

    def test_bounds(self):
        for shape in (
            (256, 8, 2049),
            (1024, 1, 65536),
            (256, 3, 1024),
            (0, 1, 512),
            (512, 0, 1024),
            (2048, 1, 1024),
            (128, 8, 4),
        ):
            self.assertFalse(eligible(*shape))
        with self.assertRaises(ValueError):
            trial.patch_sources({}, "other")

    @unittest.skipUnless(os.getenv("MP_TEST_METAL_SRC"), "requires pinned b13044")
    def test_pinned(self):
        folder = Path(os.environ["MP_TEST_METAL_SRC"])
        raw = {}
        for name, digest in trial.HASHES.items():
            data = (folder / name).read_bytes()
            self.assertEqual(sha256(data).hexdigest(), digest)
            raw[name] = data.decode()
        base = trial.build_proof.patch_sources(raw, "control")
        self.assertEqual(trial.patch_sources(raw, "control"), base)
        src = trial.patch_sources(raw, "mapOnce")
        self.assertEqual({k for k in src if src[k] != base[k]}, {trial.MAP, trial.HOST})
        self.assertEqual(src[trial.MAP].replace(trial.SHADER, ""), base[trial.MAP])
        self.assertEqual(
            src[trial.HOST].replace(trial.LAUNCH, trial.ORIGINAL), base[trial.HOST]
        )
        self.assertEqual(trial.SHADER.count("atomic_fetch_add_explicit"), 1)
        self.assertEqual(trial.SHADER.count("ids[slot]"), 1)
        self.assertEqual(trial.SHADER.count("threadgroup_barrier("), 3)
        for guard in (
            "next_down && tile_width == 64",
            "ne02%ne20 == 0",
            "rows <= 65535",
            "rows <= int64_t(ne02)*64",
            "bytes <= props_dev->max_theadgroup_memory_size",
            "ne02 <= ggml_metal_pipeline_max_theads_per_threadgroup(p)",
            "return ggml_metal_library_get_pipeline_mul_mm_id_map0(",
        ):
            self.assertIn(guard, trial.LAUNCH)
        self.assertIn("enc, 1, 1, 1, ne02, 1, 1", src[trial.HOST])
