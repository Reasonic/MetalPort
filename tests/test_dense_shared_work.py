"""CPU model of Q5_K packed affine sharing and the physical-lane fallback."""

from hashlib import sha256
import os
from pathlib import Path
import random
from struct import pack
import unittest

from validation.gguf import build_dense_shared_work as trial


def header(gains, biases):
    # The first four pairs use the low six bits. The next four use both
    # remaining high bits and the corresponding nibble of the final bytes.
    data = bytearray(12)
    for i in range(4):
        data[i] = gains[i] | ((gains[i + 4] >> 4) << 6)
        data[i + 4] = biases[i] | ((biases[i + 4] >> 4) << 6)
        data[i + 8] = (gains[i + 4] & 15) | ((biases[i + 4] & 15) << 4)
    return data


def decode(row, group):
    scales, _, _, d, dmin = row
    if group < 4:
        return d * (scales[group] & 63), dmin * (scales[group + 4] & 63)
    last = scales[group + 4]
    gain = (last & 15) | ((scales[group - 4] & 192) >> 2)
    bias = (last >> 4) | ((scales[group] & 192) >> 2)
    return d * gain, dmin * bias


class DenseSharedWork(unittest.TestCase):
    def test_packed_values_and_exchange(self):
        rng = random.Random(762)
        rows = []
        for r in range(64):
            # All six-bit values, zero, signed and subnormal half scales.
            gains = [(r + 13 * j) % 64 for j in range(8)]
            biases = [(63 - r - 7 * j) % 64 for j in range(8)]
            d = (0.0, -0.1875, 2**-24, 0.00390625)[r % 4]
            dmin = (0.015625, 0.25, 0.0)[r % 3]
            row = (
                header(gains, biases),
                rng.randbytes(128),
                rng.randbytes(32),
                d,
                dmin,
            )
            rows.append(row)
            for j in range(8):
                self.assertEqual(decode(row, j), (d * gains[j], dmin * biases[j]))

        for active in (1, 37, 64):
            sources = [rows[min(t // 2, active - 1)] for t in range(128)]
            for permute in (False, True):
                tids = list(range(128))
                if permute:
                    rng.shuffle(tids)
                decoded = 0
                for step in range(4):
                    local = [decode(sources[t], 2 * step + t % 2) for t in tids]
                    decoded += len(tids)
                    for i, t in enumerate(tids):
                        row = sources[t]
                        peer = local[i ^ 1]
                        if tids[i ^ 1] != (t ^ 1):
                            peer = decode(row, 2 * step + 1 - t % 2)
                            decoded += 1
                        for part in range(2):
                            group = 2 * step + part
                            gain, bias = local[i] if part == t % 2 else peer
                            g0, b0 = decode(row, group)
                            self.assertEqual(
                                pack("=ff", gain, bias), pack("=ff", g0, b0)
                            )
                            start = (t % 2) * 16
                            for j in range(start, start + 16):
                                low = (row[1][32 * step + j] >> (4 * part)) & 15
                                code = low | (((row[2][j] >> group) & 1) << 4)
                                self.assertEqual(
                                    pack("=e", gain * code - bias),
                                    pack("=e", g0 * code - b0),
                                )
                if permute:
                    self.assertGreater(decoded, 512)
                else:
                    self.assertEqual(decoded, 64 * 8)

    @unittest.skipUnless(os.getenv("MP_TEST_METAL_SRC"), "requires pinned b13044")
    def test_control_and_scope(self):
        raw = {}
        for name, digest in trial.HASHES.items():
            data = (Path(os.environ["MP_TEST_METAL_SRC"]) / name).read_bytes()
            self.assertEqual(sha256(data).hexdigest(), digest)
            raw[name] = data.decode()
        base = trial.build_proof.patch_sources(raw, "control")
        self.assertEqual(trial.patch_sources(raw, "control"), base)
        src = trial.patch_sources(raw, "q5SharedAffine")
        self.assertEqual([k for k in base if src[k] != base[k]], [trial.MATMUL])
        shader = src[trial.MATMUL]
        self.assertIn('host_name("kernel_mul_mm_tensor_q5_K_f32")', shader)
        self.assertIn("K >= 512 && M >= 128 && N >= 256", shader)
        self.assertIn("simd_shuffle_xor(own, ushort(1))", trial.SHARED)
        self.assertIn("if (!paired)", trial.SHARED)
        self.assertLess(shader.index(trial.PAIR), shader.index(trial.SHARED))
        original = (
            shader.replace(trial.PAIR, "")
            .replace(trial.SHARED, "")
            .replace(trial.SELECT, trial.REDUNDANT)
        )
        self.assertEqual(original, base[trial.MATMUL])
        with self.assertRaises(ValueError):
            trial.transform(original.replace("const int k = base + part64*64;", ""))

    def test_unknown_mode(self):
        with self.assertRaises(ValueError):
            trial.patch_sources({}, "wrong")
