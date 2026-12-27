import unittest
import json
from copy import deepcopy
from unittest.mock import patch

from validation.gguf.muse_direct import COUNT, DIGESTS, RATES, report, invoke
from pathlib import Path


class MuseTrialTest(unittest.TestCase):
    def setUp(self):
        def row(ms):
            return dict({k:"a"*64 for k in DIGESTS}, stats={
                **{k:1. for k in RATES}, "wall_ms":ms, "prompt_n":2048,
                "fresh_n":2048, "predicted_n":COUNT, "depth":0, "predictor":"direct",
                "cache_n":0, "draft_n":0, "prompt_ends":[2048], "fallback":""})
        self.rows = [dict(round=i, order=["lab","stock"] if i%2 else ["stock","lab"],
                          stock=row(100.),lab=row(96.)) for i in range(5)]

    def test_timing(self):
        self.assertFalse(report(self.rows[:4],2048)["clears_timing_gate"])
        full = report(self.rows,2048)
        self.assertTrue(full["clears_timing_gate"])
        self.assertAlmostEqual(full["median_savings_pct"],4.)

    def test_work_and_scores(self):
        for key in DIGESTS:
            rows=deepcopy(self.rows)
            rows[-1]["lab"][key]="f"*64
            with self.assertRaises(ValueError):
                report(rows,2048)
        for key,value in (("prompt_n",2047), ("fresh_n",2047), ("depth",1),
                          ("cache_n",1), ("draft_n",1), ("prompt_ends",[1024,2048]),
                          ("wall_ms",float("nan")), ("predicted_n",16), ("predictor","auto")):
            rows=deepcopy(self.rows)
            rows[2]["lab"]["stats"][key]=value
            with self.assertRaises(ValueError):
                report(rows,2048)

    def test_order(self):
        self.rows[2]["order"].reverse()
        with self.assertRaises(ValueError):
            report(self.rows,2048)

    @patch("validation.gguf.muse_direct.subprocess.run")
    def test_prefill_diagnostic(self, run):
        caps = dict(protocol=2, architecture="muse-glimmer", plugin="none", mtp=False)
        stats = dict(cache_n=0, draft_n=0, depth=0, fresh_n=2, prompt_n=2,
                     predictor="direct", fallback="", predicted_n=1, prompt_ends=[2])
        result = dict(tokens=[7], input_ids=[1,2], stats=stats, scores_sha256="a"*64)
        run.return_value.returncode = 0
        for bad in (False, True):
            stats["cache_n"] = int(bad)
            run.return_value.stdout = "\n".join(map(json.dumps, (caps,dict(tokens=[0]*4),result)))
            if bad:
                with self.assertRaises(ValueError):
                    invoke(Path("."), "model", [1,2], first_only=True)
            else:
                row = invoke(Path("."), "model", [1,2], first_only=True)
                self.assertEqual(row["first_score_sha256"], "a"*64)
                self.assertNotIn("stats", row)
                requests = [json.loads(x) for x in run.call_args.kwargs["input"].splitlines()]
                self.assertEqual([r["max_tokens"] for r in requests], [4,1])
