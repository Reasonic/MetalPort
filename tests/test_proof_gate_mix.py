"""CPU checks for cooperative projected-gate mixing. Device parity is separate."""

import ctypes
import hashlib
import math
import os
from pathlib import Path
import struct
import unittest

from validation.gguf import build_proof_gate_mix as trial


class GateMix(unittest.TestCase):
    def test_reject_unknown_and_drift(self):
        with self.assertRaises(ValueError):
            trial.patch_sources({}, "unknown")
        with self.assertRaises(ValueError):
            trial._local_kernel("acc.store(output);")

    def test_strided_mix_against_vector_control(self):
        # Use two complete token tiles and eight feature tiles, including the
        # last column of the last stream. Supply the same projected FP32 data
        # to both epilogues. This does not emulate MPP matmul or Metal exp.
        width, count = 512, 128
        fma = ctypes.CDLL(None).fmaf
        fma.argtypes = (ctypes.c_float,) * 3
        fma.restype = ctypes.c_float

        def f32(x):
            return ctypes.c_float(x).value

        def sigmoid(x):
            return f32(1 / f32(1 + f32(math.exp(-x))))

        probs = tuple(sigmoid(x) for x in (-80, -4, -0.25, 0, 0.5, 4, 80))
        scale = f32(0.37)

        def mix(index, prev):
            value = f32((index * 269 % 130363 - 65181) / 173)
            return fma(value, probs[(index * 17) % len(probs)], prev)

        expected = bytearray(4 * width * count)
        actual = bytearray(len(expected))
        seen = bytearray(width * count)
        for t in range(count):
            for v in range(width // 4):
                values = [0.0] * 4
                for h in range(4):
                    vec = (t * 4 + h) * (width // 4) + v
                    values = [mix(4 * vec + j, values[j]) for j in range(4)]
                struct.pack_into(
                    "=4f",
                    expected,
                    4 * (t * width + 4 * v),
                    *(scale * x for x in values),
                )

        # Vary ownership with a permutation of all 4096 logical destinations.
        # The hidden load and the output store must use the same local layout.
        for start in range(0, count, 64):
            for column in range(0, width, 64):
                for slot in range(4096):
                    row, col = divmod((slot * 1669 + 791) % 4096, 64)
                    acc = 0.0
                    for h in range(4):
                        base = (start * 4 + h) * width + column
                        acc = mix(base + row * width * 4 + col, acc)
                    out = start * width + column + row * width + col
                    seen[out] += 1
                    struct.pack_into("=f", actual, out * 4, scale * acc)
        self.assertEqual(seen, bytes([1]) * (width * count))
        self.assertEqual(actual, expected)

    @unittest.skipUnless(os.getenv("MP_TEST_METAL_SRC"), "requires pinned b13044")
    def test_pinned_sources(self):
        folder = Path(os.environ["MP_TEST_METAL_SRC"])
        raw = {}
        for name, digest in trial.HASHES.items():
            data = (folder / name).read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), digest)
            raw[name] = data.decode()
        baseline = trial.build_long_gate.patch_sources(raw, "longGateLaunch")
        self.assertEqual(trial.patch_sources(raw, "control"), baseline)
        candidate = trial.patch_sources(raw, "proofGateMix")
        self.assertEqual(
            {k for k in baseline if baseline[k] != candidate[k]},
            {trial.MATMUL, trial.HOST},
        )
        shader = candidate[trial.MATMUL]
        start = shader.index("kernel void " + trial.LOCAL)
        local = shader[start : shader.index("\n}", start) + 2]
        self.assertEqual(shader.replace("\n\n" + local, ""), baseline[trial.MATMUL])
        control = baseline[trial.MATMUL]
        loop = "    for (int h = 0; h < dims.w; ++h)"
        end = "            mm.run(x, w, acc);\n        }"
        first = control.index(loop, control.index("kernel void " + trial.KERNEL))
        self.assertIn(control[first : control.index(end, first) + len(end)], local)
        self.assertEqual(local.count("threadgroup_barrier("), 2)
        self.assertNotIn("acc.store(", local)
        self.assertEqual(
            local.count(
                "get_destination_cooperative_tensor<decltype(b), decltype(w), float>()"
            ),
            3,
        )
        for fragment in (
            "mixed[i] = 0.0f;",
            "(ulong(start)*dims.w + h)*width + column",
            "array<int, 2>({1, width*dims.w})",
            "state.load(rows);",
            "const float gate = acc[i];",
            "1.0f/(1.0f + exp(-gate))",
            "mixed[i] = fma(value, prob, prev);",
            "mixed[i] = scale*mixed[i];",
            "dst + ulong(start)*width + column",
            "array<int, 2>({1, width})",
            "mixed.store(out);",
        ):
            self.assertIn(fragment, local)
        host = candidate[trial.HOST]
        self.assertIn("bool local_mix = mix->ne[1] % 64 == 0;", host)
        self.assertIn(f'local_mix ? "{trial.LOCAL}" : "{trial.KERNEL}"', host)
        self.assertIn(
            "ggml_metal_pipeline_max_theads_per_threadgroup(pipeline) < 128", host
        )
        self.assertIn("local_mix = false;", host)
        self.assertIn("local_mix ? 4096 : 16384", host)
        self.assertIn("enc, (dims[2]+63)/64, dims[1]/64, 1, 128, 1, 1", host)


if __name__ == "__main__":
    unittest.main()
