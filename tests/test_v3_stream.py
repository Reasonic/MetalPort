"""Small, network-free layout and corruption fixtures for V3 streaming."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from benchmarks.field.v3_ranges import Checkpoint, digest
from benchmarks.field.v3_stream import Reader, cache_hashes, validate_schema


class RangeReads(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.c = c = Checkpoint.__new__(Checkpoint)
        c.root = Path(temp.name)
        c.verified = set()
        c.online = False
        self.key = "model.layers.3.mlp.experts.127.gate_proj.weight"
        self.scale = self.key + "_scale_inv"
        self.group = (3, 127)
        self.x = (
            torch.arange(256 * 32).view(256, 32).remainder(30).to(torch.float8_e4m3fn)
        )
        self.s = torch.tensor([[0.25], [0.125]])
        c.tensors = {
            self.key: (1, 35, 8227, [256, 32], "F8_E4M3"),
            self.scale: (2, 39, 47, [2, 1], "F32"),
        }
        c.groups = {self.group: [self.key, self.scale]}
        self.part = c.root / "1-35-8227"
        self.part.write_bytes(self.x.view(torch.uint8).numpy().tobytes())
        (c.root / "2-39-47").write_bytes(self.s.numpy().tobytes())
        c.lock = {p.name: digest(p) for p in c.root.iterdir()}

    def reader(self):
        return Reader(self.c, self.group, set())

    def test_31_cross_file_scales(self):
        r = self.reader()
        w, s = r.pair(self.key, (128, 32), 1, 2)
        self.assertTrue(torch.equal(w.float(), self.x[128:].float()))
        self.assertTrue(torch.equal(s, self.s[1:]))

    def test_32_partial_rows_skip_other_rank(self):
        # Count bytes read after the range identity has already been checked.
        r = self.reader()
        with patch.object(Path, "open", autospec=True, side_effect=Path.open) as op:
            x = r.read(self.key, (128, 128))
        self.assertEqual(op.call_count, 1)
        self.assertEqual(x.untyped_storage().nbytes(), 4096)
        self.assertTrue(torch.equal(x.float(), self.x[128:].float()))

    def test_33_midtile_rank_uses_global_scales(self):
        w, s = self.reader().pair(self.key, (64, 32), 1, 4)
        self.assertEqual(w.shape, self.x.shape)
        self.assertTrue(torch.equal(s, self.s))

    def test_34_split_inside_a_tensor(self):
        r = self.reader()
        data = self.part.read_bytes()
        a, b = self.c.root / "a", self.c.root / "b"
        a.write_bytes(data[:913])
        b.write_bytes(data[913:])
        r.paths = [(1, 35, 948, a), (1, 948, 8227, b)]
        self.assertTrue(torch.equal(r.read(self.key).float(), self.x.float()))

    def test_35_truncation(self):
        self.part.write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "Truncated"):
            self.reader()

    def test_36_corrupt_cached_bytes(self):
        self.reader()
        self.part.write_bytes(b"X" * 8192)
        with self.assertRaisesRegex(ValueError, "digest"):
            self.reader()

    def test_37_unpinned_route_rejected_before_download(self):
        self.c.online = True
        with (
            patch("benchmarks.field.v3_ranges.download") as fetch,
            self.assertRaisesRegex(ValueError, "absent"),
        ):
            self.c.fetch((3, 1, 32))
        fetch.assert_not_called()

    def test_38_discontinuous_files(self):
        r = self.reader()
        r.paths[0] = (1, 36, 8227, self.part)
        with self.assertRaisesRegex(ValueError, "gap"):
            r.read(self.key)

    def test_39_unused_expert_fields(self):
        self.c.groups[self.group].append("extra")
        with self.assertRaisesRegex(ValueError, "Unused"):
            validate_schema({"w": self.x}, {self.group: {"w": self.key}}, self.c, 0, 1)

    def test_40_detect_cache_mutation(self):
        m = torch.nn.Module()
        block = torch.nn.Module()
        block.attn = torch.nn.Module()
        block.attn.kv_cache = torch.ones(1, 2, 32)
        block.attn.pe_cache = torch.ones(1, 2, 8)
        m.layers = torch.nn.ModuleList([block])
        old = cache_hashes(m, 1)
        block.attn.kv_cache[:, 1] = 2
        self.assertEqual(old, cache_hashes(m, 1))
        block.attn.pe_cache[:, 0] = 3
        self.assertNotEqual(old, cache_hashes(m, 1))


class ModelIdentity(unittest.TestCase):
    def test_r1_has_separate_cache_and_downloads(self):
        import hashlib
        from benchmarks.field import v3_ranges as vr

        # The two upstream checkpoints actually share index and header hashes.
        # Provide identical headers but different bytes at the same offset.
        def sha(data):
            return hashlib.sha256(data).hexdigest()

        header = (2).to_bytes(8, "little") + b"{}"
        index = b'{"weight_map":{}}'
        base = (
            f"https://huggingface.co/deepseek-ai/DeepSeek-R1/resolve/{vr.R1_REVISION}/"
        )

        def fetch(path, name, limit, span=None, *, base):
            if name == "model.safetensors.index.json":
                data = index
            elif name in ("tokenizer.json", "config.json"):
                data = name.encode()
            elif span == (0, 1048576):
                data = header
            else:
                self.assertEqual(span, (10, 13))
                data = b"one"
            path.write_bytes(data)

        with (
            tempfile.TemporaryDirectory() as temp,
            patch.multiple(
                vr,
                INDEX_SHA=sha(index),
                R1_TOKENIZER_SHA=sha(b"tokenizer.json"),
                R1_CONFIG_SHA=sha(b"config.json"),
                HEADER_SHA=sha(header * 163),
            ),
            patch.object(vr, "download", side_effect=fetch) as download,
        ):
            root = Path(temp)
            v3 = root / "1-10-13"
            v3.write_bytes(b"old")
            r1 = Checkpoint(root, online=True, model="r1")
            self.assertEqual(r1.revision, vr.R1_REVISION)
            self.assertEqual(r1.root, root / vr.R1_REVISION)
            self.assertEqual(r1.fetch((1, 10, 13)).read_bytes(), b"one")
            self.assertEqual(v3.read_bytes(), b"old")
            self.assertEqual(download.call_count, 167)
            self.assertTrue(
                all(c.kwargs["base"] == base for c in download.call_args_list)
            )
            download.reset_mock()
            offline = Checkpoint(root, model="r1")
            with self.assertRaises(FileNotFoundError):
                offline.fetch((1, 13, 16))
            with self.assertRaisesRegex(ValueError, "Wrong checkpoint"):
                Checkpoint(offline.root, model="v3")
            (offline.root / "config.json").write_bytes(b"invalid")
            with self.assertRaisesRegex(ValueError, "Wrong checkpoint"):
                Checkpoint(root, model="r1")
            download.assert_not_called()

    def test_revision_must_match_both_ranks(self):
        from benchmarks.field.v3_ranges import R1_REVISION, REVISION
        from benchmarks.field.v3_verify import describe
        from types import SimpleNamespace

        rank = dict(rank=0, world=2, revision=REVISION, prompt=[0], tokens=[14])
        with self.assertRaisesRegex(ValueError, "Wrong rank or revision"):
            describe(SimpleNamespace(revision=R1_REVISION), [rank, dict(rank, rank=1)])


class GenerationBenchmark(unittest.TestCase):
    def test_distinct_ranges_per_step_and_across_prompt_positions(self):
        from benchmarks.field.v3_benchmark import step_weights

        class Weights:
            def spans(self, group):
                layer, expert = group
                if expert is None:
                    return [(0, 0, 5)] if layer == -1 else []
                return [(layer, expert * 10, expert * 10 + 10)]

        prompt = [(i, [[1, 2], [2, 3]], []) for i in range(3, 61)]
        decode = [(i, [[1, 4]], []) for i in range(3, 61)]
        rank = dict(tokens=[14, 342], routes=prompt + decode)
        self.assertEqual(
            step_weights(Weights(), rank),
            [
                dict(active_bytes=1745, new_bytes=1745),
                dict(active_bytes=1165, new_bytes=580),
            ],
        )

    def test_first_prediction_excluded_from_decode_rate(self):
        from benchmarks.field.v3_benchmark import timing

        row = timing(dict(seconds=13, step_seconds=[8, 1, 3]), 15)
        self.assertEqual(row["prefill_s"], 8)
        self.assertEqual(row["decode_tokens_per_s"], 0.5)
        self.assertEqual(row["decode_s_per_token"], 2)
        self.assertEqual(row["worker_s"], 13)
        self.assertEqual(row["process_wall_s"], 15)
        with self.assertRaisesRegex(ValueError, "cached token"):
            timing(dict(seconds=10, step_seconds=[8]), 12)
        with self.assertRaisesRegex(ValueError, "wall time"):
            timing(dict(seconds=10, step_seconds=[5, 4]), 9)

    def test_repeat_requires_logits_caches_and_routes(self):
        from benchmarks.field.v3_verify import compare_repeat

        item = dict(
            routes=[3],
            tokens=[14],
            cache=["original"],
            top=["first"],
            local_fields=4,
            prompt=[0],
            prefix_preserved=True,
        )
        with patch(
            "benchmarks.field.v3_verify.describe",
            return_value=({"torch": "test"}, ["a"]),
        ):
            for key in item:
                changed = dict(item)
                changed[key] = False if key == "prefix_preserved" else ["different"]
                with self.subTest(key=key), self.assertRaises(ValueError):
                    compare_repeat(None, [item, item], [item, changed])
