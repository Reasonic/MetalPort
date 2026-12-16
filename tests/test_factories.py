import unittest
from unittest.mock import patch

import torch

from metalport.factories import _same_bytes, _wins, tune_factories


def fake_report(left, right):
    return dict(selected="mps", results={"default": {"warm_ms": left}, "mps": {"warm_ms": right}})


class FactoryRules(unittest.TestCase):
    def test_bytes(self):
        a = torch.tensor([1., -0.])
        self.assertTrue(_same_bytes(None, a, a.clone()))
        self.assertFalse(_same_bytes(None, a, a.abs()))
        self.assertFalse(_same_bytes(None, torch.ones(2, 2), torch.ones(2, 2).T))

    def test_requires_speedup_on_every_example(self):
        self.assertTrue(_wins(fake_report([[10,10,10]], [[9,11,9]]), 1.03))
        self.assertFalse(_wins(fake_report([[10]*3,[10]*3], [[8]*3,[9.9]*3]), 1.03))
        self.assertFalse(_wins(fake_report([[5,10,10]], [[6,6,11]]), 1.03))
        self.assertFalse(_wins({"selected":"default"}, 1.03))

    def test_preconditions(self):
        with self.assertRaises(RuntimeError):
            tune_factories(torch.neg, [])
        with torch.inference_mode():
            for examples in ([], [()], [(torch.ones(1),)]):
                with self.assertRaises(ValueError):
                    tune_factories(torch.neg, examples)


@unittest.skipUnless(torch.backends.mps.is_available(), "MPS required")
class FactoryMPS(unittest.TestCase):
    @torch.inference_mode()
    def test_output_mismatch(self):
        def f(x):
            return x + float(torch.zeros(1).is_mps)
        x = torch.ones(3, device="mps")
        run, report = tune_factories(f, [(x,)], repeats=3)
        self.assertIs(run, f)
        self.assertEqual(report["selected"], "default")
        self.assertIn("rejected", report["results"]["mps"])
        self.assertFalse(torch.zeros(1).is_mps)

    @torch.inference_mode()
    def test_candidate_exception(self):
        def f(x):
            if torch.ones(1).is_mps:
                raise TypeError("requires CPU")
            return x * 2
        x = torch.ones(2, device="mps")
        run, report = tune_factories(f, [(x,)])
        self.assertEqual(report["rejected"], "TypeError")
        self.assertIs(run, f)
        self.assertFalse(torch.zeros(1).is_mps)
        with self.assertRaisesRegex(ValueError, "original error"):
            tune_factories(lambda x: int("original error"), [(x,)])

    @torch.inference_mode()
    def test_scoped_signature_and_restore(self):
        trace = []
        def f(x):
            trace.append(torch.zeros(1).device.type)
            return x * 2
        x = torch.ones((3,3), device="mps")
        with patch("metalport.factories.select", return_value=fake_report([[10]*3], [[8]*3])):
            run, _ = tune_factories(f, [(x,)])
        run(x)
        run(x.T)
        run(x[1:])
        run(x.half())
        run(x=x)
        with torch.inference_mode(False):
            run(x)
        self.assertEqual(trace, ["mps"]+["cpu"]*5)
        self.assertFalse(torch.zeros(1).is_mps)
