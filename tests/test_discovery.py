import unittest
from validation.gguf.discovery import decide, priority


class DiscoveryTest(unittest.TestCase):
    def test_order(self):
        self.assertEqual(priority([800, 1200], .25, .5, 2), 50)
        self.assertLess(priority([1500, 100], .25, .5, 2), 50)
        for x in (0, -1, float("nan")):
            with self.assertRaises(ValueError):
                priority([800, 1200], .25, .5, x)

    def test_screen(self):
        self.assertEqual(decide([1.2], [1]), "full")
        self.assertEqual(decide([.2], [.8]), "reverse")
        self.assertEqual(decide([.2], [.3]), "defer")
        self.assertEqual(decide([2], [-.1]), "defer")
        self.assertEqual(decide([.2, 1.1], [.8, .55]), "full")
        self.assertEqual(decide([.2, 1.1], [2., -.1]), "defer")
        for short, long in [([], []), ([1], []), ([float("nan")], [2])]:
            with self.assertRaises(ValueError):
                decide(short, long)
