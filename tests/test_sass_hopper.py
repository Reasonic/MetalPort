"""Invariants for Hopper machine-code translation with no CUDA dependency."""

import struct
import unittest

from metalport.compiler import sass_cfg as cfg
from metalport.compiler import sass_hopper as hopper
from metalport.compiler.sass_calls import defer_carries
from metalport.compiler.sass_targets import TOOLKIT, decode
from metalport.runtime import Unsupported

NOP = (0x7918, 0)
ENTRY = (0xA00FF017B82, 0x800)
BRANCH = (0x947, 0x3800000)
LDC = (0x8600FF047B82, 0xA00)
LOAD = (0x604047981, 0xC1E1B00)


def linear(n):
    return {j: (j + 1,) if j + 1 < n else () for j in range(n)}


def decoded(*words):
    binary = b"".join(struct.pack("<QQ", *w) for w in words)
    return list(struct.iter_unpack("<QQ", decode(binary, 90)))


class Hopper(unittest.TestCase):
    def test_branch_sign_and_alignment(self):
        for disp in (0, 16, 0x3F0, 0x400, 0x17FFFE0, -16, -0x400, -0x1000):
            bits = disp & ((1 << 40) - 1)
            wire = (bits >> 10 << 34) | ((bits >> 2 & 255) << 16) | 0x7947
            self.assertEqual(
                decoded(ENTRY, (wire, BRANCH[1]))[1],
                ((disp & 0xFFFFFFFF) << 32 | 0x7947, BRANCH[1]),
            )
        for invalid in (0x17947, 0x8000000000000000 | 0x7947):
            with self.assertRaises(Unsupported):
                decoded(ENTRY, (invalid, BRANCH[1]))
        with self.assertRaises(Unsupported):
            decoded(NOP)

    def test_entry_metadata(self):
        record = struct.pack("<III", 0x82F04, 3, 64)
        self.assertEqual(hopper.registers(record, 3), 64)
        for data in (
            record[:-1],
            record + record,
            record[:8] + bytes(4),
            record[:8] + struct.pack("<I", 256),
        ):
            with self.assertRaises(Unsupported):
                hopper.registers(data, 3)
        meta = (
            TOOLKIT
            + bytes.fromhex("03500000 03190000")
            + bytes(12)
            + bytes.fromhex("0436040008000000")
        )
        self.assertTrue(hopper.entry_info(meta).startswith(TOOLKIT))
        for i in (0, len(TOOLKIT), -24, -1):
            bad = bytearray(meta)
            bad[i] ^= 1
            with self.assertRaises(Unsupported):
                hopper.entry_info(bytes(bad))

    def test_converging_parameter_root(self):
        edges = linear(7)
        edges[2] = (5, 3)
        parents = cfg.predecessors([NOP] * 7, edges)
        writes = [{}, {4: "address", 5: "high"}, {}, {8: "word"}, {}, {}, {}]
        offsets = {1: (4, 5, 0, "0")}

        def root():
            return cfg.parameter_root(6, 4, parents, writes, offsets)

        self.assertEqual(root(), 1)
        writes[3][5] = "word"
        self.assertIsNone(root())
        writes[3] = {4: "address", 5: "high"}
        offsets[3] = (4, 5, 1, "0")
        self.assertIsNone(root())
        writes[3] = {}
        offsets[1] = (4, 5, 0, "%d4")
        self.assertIsNone(root())
        offsets[1] = (4, 5, 0, "0")
        parents[3].append((5, True))
        self.assertIsNone(root())

    def test_conditional_pair_requires_proved_contradiction(self):
        # P0 selects the pair and guards the later use. The other path
        # clobbers the high word. Retesting a different predicate is unsafe.
        words = [NOP, BRANCH, NOP, (0x7947, BRANCH[1]), LDC, NOP, BRANCH, LOAD, NOP]
        edges = linear(len(words))
        edges.update({1: (4, 2), 3: (5,), 6: (7, 8)})
        writes = [{}, {}, {5: "word"}, {}, {4: "address", 5: "high"}, {}, {}, {}, {}]
        parents = cfg.predecessors(words, edges)

        def valid():
            sites = set()
            return cfg.guarded_word(
                words, parents, writes, 7, 4, "pair", sites
            ) and sites == {4}

        self.assertTrue(valid())
        words[6] = (0x1947, BRANCH[1])
        self.assertFalse(valid())
        words[6] = BRANCH
        writes[5][512] = "predicate"
        self.assertFalse(valid())
        writes[5] = {5: "word"}
        self.assertFalse(valid())

    def test_split_parameter_halves(self):
        roots = {(1024, 1025, None), (1026, 1027, None)}
        pairs = cfg.transfer(
            roots, {262: "address", 263: "high"}, (262, 263, 1024), None, None
        )
        for root in (1025, 1027):
            updated = cfg.transfer(
                pairs, {272: "high", 263: "word"}, (272, root), None, None
            )
            self.assertEqual((262, 272, None) in updated, root == 1025)
            self.assertNotIn((262, 263, None), updated)
        with self.assertRaises(Unsupported):
            cfg.transfer(roots, {}, (4, 5, 1030), None, None)

    def test_carry_regeneration(self):
        seq = [(0x81A107C36, 0x8000000), (0x81AFF7C10, 0xFF1E0FF), NOP]

        def order(labels=set()):
            return hopper.normalize_carries(seq, linear(3), labels, {})

        self.assertEqual(order(), [seq[1], seq[0], NOP])
        self.assertEqual(order({1}), seq)
        seq[0] = (0x81A1A7C36, 0x8000000)
        self.assertEqual(order(), seq)
        seq[0] = (0x91A107C36, 0x8000000)
        self.assertEqual(order(), seq)

    def test_store_dependency_includes_upper_word(self):
        add = (0x1D02027210, 0x7F5E0FF)
        store = (0x120E001986, 0xC101B06)
        seq = [add, store, NOP]
        defer_carries(seq, linear(3), set(), {})
        self.assertEqual(seq, [store, add, NOP])
        writes_high = (0x1D02137210, add[1])
        seq = [writes_high, store, NOP]
        defer_carries(seq, linear(3), set(), {})
        self.assertEqual(seq, [writes_high, store, NOP])

    def test_uniform_load_proof(self):
        words = [NOP, NOP, NOP, NOP, BRANCH, NOP, LOAD]
        edges = linear(7)
        edges[4] = (6, 5)
        moves = {1: (4, 261), 3: (5, 262)}
        writes = [{}, {4: "address"}, {}, {5: "high"}, {}, {}, {}]

        def valid():
            return hopper.uniform_address(6, 4, words, edges, {6}, {}, writes, moves)

        self.assertTrue(valid())
        writes[5][5] = "word"
        self.assertFalse(valid())
        writes[5] = {}
        writes[2][262] = "high"
        self.assertFalse(valid())
        writes[2] = {}
        moves[1] = (4, 2)
        self.assertFalse(valid())
