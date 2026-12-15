"""Reject false positives in the FastWan fusion comparison."""
import copy
import unittest

try:
    from verify_fastwan_fusion import STEPS, validate_pair
except ModuleNotFoundError as exc:
    if exc.name not in {"numpy", "imageio_ffmpeg"}:
        raise
    validate_pair = None


@unittest.skipIf(validate_pair is None, "Requires the video test dependencies")
class Verification(unittest.TestCase):
    def setUp(self):
        self.ref = dict(settings=dict(height=720, width=1280, frames=160, steps=3, head_chunk=1),
                        query_rows=8192, attention="global dense", generated_frames=161, tokens=147600,
                        model="same", torch="same", mlx="same", resumes=0, total_seconds=6,
                        denoise_seconds=3, stages={k:dict(seconds=1) for k in STEPS})
        self.test = copy.deepcopy(self.ref)
        self.test.update(fused_rotary=True, fused_calls=dict.fromkeys(STEPS, 1140))

    def test_includes_tail_chunk(self):
        self.assertEqual(validate_pair(self.ref, self.test), (1, 16, 41, 90, 160))
        self.test["fused_calls"]["522"] -= 1
        with self.assertRaises(ValueError):
            validate_pair(self.ref, self.test)

    def test_unmatched_or_invalid_times(self):
        for change in (dict(mlx="different"), dict(resumes=1), dict(tokens=147601),
                       dict(total_seconds=float("inf")), dict(denoise_seconds=2),
                       dict(query_rows=2048), dict(fused_rotary=False)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_pair(self.ref, {**self.test, **change})
        self.test["settings"]["decoder"] = "different"
        with self.assertRaises(ValueError):
            validate_pair(self.ref, self.test)
