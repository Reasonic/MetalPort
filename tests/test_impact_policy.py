import unittest

from validation.gguf.impact_policy import exposure, screen_action


class ScreenTest(unittest.TestCase):
    def test_decisions(self):
        self.assertEqual(screen_action([-0.1], [0.1]), "defer")
        self.assertEqual(screen_action([-1], [5]), "defer")
        self.assertEqual(screen_action([0.3], [0.4]), "reverse")
        self.assertEqual(screen_action([0.3, -0.1], [0.4, 0.5]), "defer")
        self.assertEqual(screen_action([0.3, 0.4], [0.4, 0.6]), "full")
        self.assertEqual(screen_action([1], [1], incremental=False), "reverse")
        self.assertEqual(screen_action([0.6], [0.4], incremental=False), "defer")
        self.assertEqual(screen_action([3], [4], incremental=False), "full")
        for a, b in (([], []), ([1], []), ([float("nan")], [1])):
            with self.assertRaises(ValueError):
                screen_action(a, b)

    def test_exposure(self):
        part = dict(operations_ms={"projection q5_K:a": 4, "projection q5_K:b": 6},
                    components_ms={"attention": 20}, mean_ms=100)
        trace = {"phases": {"prompt/2048": part, "verification/4": part}}
        stats = dict(prompt_ms=100, target_ms=50, wall_ms=200)
        self.assertEqual(exposure(trace, stats, "projection q5_K:"), 15)
        self.assertEqual(exposure(trace, stats, "attention"), 30)
