import unittest
from validation.gguf.suffix_probe import SuffixHistory, replay


class SuffixTests(unittest.TestCase):
    def test_only_observed_continuations(self):
        history = SuffixHistory([1, 2, 3, 4, 5, 1, 2])
        self.assertEqual(history.propose(2, 7), [3, 4, 5, 1, 2])
        self.assertEqual(history.propose(3, 7), [])
        history.commit(3)
        self.assertEqual(history.propose(3, 2), [4, 5])
        self.assertEqual(SuffixHistory([1, 2, 3]).propose(2, 7), [])

    def test_longest_match_over_recency(self):
        history = SuffixHistory([1, 2, 3, 7, 9, 2, 3, 8, 1, 2, 3])
        self.assertEqual(history.propose(2, 1), [7])

    def test_miss_commits_exactly_one_correction(self):
        result = replay([7, 8, 9, 4, 2, 7], [8, 9, 1, 0], 2, 8)
        self.assertEqual(result["accepted"], 1)
        self.assertEqual(result["cycles"], 2)
        self.assertEqual(result["verified_widths"], {3: 1, 1: 1})

    def test_tail_and_no_reuse(self):
        result = replay([1, 2, 3, 4, 5, 6, 7, 8, 1], [2, 3, 4, 5], 2, 8)
        self.assertEqual(result["cycles"], 1)
        self.assertEqual(result["accepted"], 2)
        self.assertEqual(replay([], list(range(90)), 2, 8)["cycles"], 89)
