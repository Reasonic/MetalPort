"""Combine shape evidence without assuming a particular GPU transition."""

import unittest
from unittest.mock import patch

import torch
from metalport import graph_alignment as alignment


class Calibration(unittest.TestCase):
    def test_independent_attention_probes(self):
        gen = torch.Generator().manual_seed(771)
        original = gen.get_state()
        outcomes = [
            ({3}, (0, 1, 2, 1, 1, 1)),
            ({4}, (0, 1, 2, 3, 1, 1)),
            ({5}, (0, 1, 2, 1, 4, 1)),
        ]
        with patch.object(alignment, "_attention_probe", side_effect=outcomes) as check:
            events, widths = alignment._attention(8, 64, True, 5, gen, 8, False)
        self.assertEqual(events, {3, 4, 5})
        self.assertEqual(widths, (0, 1, 2, 3, 4, 1))
        seeds = {c.args[4].initial_seed() for c in check.call_args_list}
        self.assertEqual(len(seeds), 3)
        self.assertTrue(torch.equal(original, gen.get_state()))
