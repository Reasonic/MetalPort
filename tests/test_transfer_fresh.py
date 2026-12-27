"""Check pairing and failure handling without a model or GPU."""
import unittest

from validation.gguf import transfer_fresh as fresh


def cell(ms, scores="a", work=(3, 2)):
    return {"copy": dict(ms=ms, scores=scores, work=list(work))}


class Worker:
    def __init__(self, scores=("s", "s"), drafts=4):
        self.scores, self.drafts = dict(zip(("direct", "lookup"), scores)), drafts

    def generate_ids(self, ids, max_tokens, predictor, audit):
        stats = dict(cache_n=0, prompt_n=len(ids), predictor=predictor, draft_n=self.drafts,
                     accepted_n=1, widths=[1], rejections=[0], prompt_ends=[1])
        return dict(input_ids=ids, tokens=[7, 8], text="x", stats=stats,
                    scores_sha256=self.scores[predictor] if audit else None)


class FreshTransferTest(unittest.TestCase):
    refs = {"copy": ([1, 2, 3], [7, 8], "x")}

    def test_summary_uses_process_pairs(self):
        rows = [dict(control=cell([10, 10, 90]), candidate=cell([9, 9, 9])),
                dict(control=cell([10, 10, 10]), candidate=cell([11, 11, 11]))]
        out = fresh.summarize(rows)["copy"]
        self.assertEqual(out["wins"], 1)
        self.assertAlmostEqual(out["saved_percent"][0], 10)
        self.assertAlmostEqual(out["saved_percent"][1], -10)

    def test_summary_rejects_changes(self):
        for other in (cell([1], scores="b"), cell([1], work=(3, 1))):
            with self.assertRaises(ValueError):
                fresh.summarize([dict(control=cell([1]), candidate=other)])

    def test_visit(self):
        out = fresh.visit(Worker(), self.refs, 3)["copy"]
        self.assertEqual((out["scores"], len(out["ms"])), ("s", 3))
        for bad in (Worker(scores=("s", "t")), Worker(drafts=0)):
            with self.assertRaises(ValueError):
                fresh.visit(bad, self.refs, 1)

    def test_changed_tokens(self):
        with self.assertRaises(ValueError):
            fresh.visit(Worker(), {"copy": ([1], [7, 9], "x")}, 1)


if __name__ == "__main__":
    unittest.main()
