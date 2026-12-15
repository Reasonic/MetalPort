import copy
import unittest
from unittest.mock import patch
import torch
from metalport import paired
from metalport.runtime import session, synchronizer


class Paired(unittest.TestCase):
    def test_stages_and_protocol(self):
        order=[]
        def variant(name):
            def run(x,mark):
                order.append(name)
                y=x.square()
                mark("square")
                z=y+1
                mark("add")
                return z
            return run
        models={name:variant(name) for name in ("first","second")}
        data={"x":torch.ones(12)}
        stages=["square","add"]
        rows=paired.measure("cpu",data,models,stages,lambda c,k,out:out.sum().item(),repeats=2)
        self.assertEqual(order,["second","first","first","second","second","first"])
        self.assertEqual(rows["x"]["first"]["quality"],24)
        protocol=dict(inputs=list(data),modes=list(models),stages=stages,repeats=2)
        ref=dict(protocol=protocol,rows=rows)
        other=copy.deepcopy(ref)
        for row in other["rows"]["x"].values():
            for s in row["samples"]:
                for stage in s:
                    s[stage]/=2
        result=paired.compare(ref,other,lambda a,b:self.assertEqual(a["quality"],b["quality"]))
        self.assertAlmostEqual(result["ratios"]["first"]["candidate_speedup"],2)
        other["protocol"]["precision"]="different"
        with self.assertRaises(ValueError):
            paired.compare(ref,other,lambda a,b:None)
        rows["x"]["first"]["samples"][0]["total"]=float("nan")
        with self.assertRaises(ValueError):
            paired.summarize(protocol,rows)

    def test_missing_stage(self):
        with self.assertRaises(ValueError):
            paired.measure("cpu",{"x":1},{"a":lambda x,mark:x},["forward"],lambda *a:0)

    def test_sync_index_and_no_fallback(self):
        with patch.object(torch.cuda,"synchronize") as sync:
            synchronizer("cuda:2")()
            sync.assert_called_once_with(torch.device("cuda:2"))
        with patch.object(torch.cuda,"is_available",return_value=False):
            with self.assertRaises(RuntimeError),session("cuda"):
                pass

    def test_cuda_preflight_or_unavailable(self):
        import race_tripo
        if torch.cuda.is_available():
            race_tripo.preflight("cuda")
        else:
            with self.assertRaisesRegex(RuntimeError,"No CUDA device"):
                race_tripo.configure("cuda")

    def test_paired_report_gates(self):
        import race_tripo as race
        import json
        saved=json.loads((race.ROOT/"evidence/paired_mps.json").read_text())
        self.assertEqual(saved["protocol"],race.protocol())
        self.assertEqual(saved["median_ms"],paired.summarize(saved["protocol"],saved["rows"]))
        # In-memory duplicate for comparator tests, never persisted as a measurement.
        other=copy.deepcopy(saved)
        with self.assertRaises(ValueError):
            race.compare(saved,other)
        other["host"].update(backend="cuda",gpu="test fixture")
        result=race.compare(saved,other)
        self.assertEqual(result["ratios"]["fused_mixed"]["candidate_speedup"],1.)
        other["rows"]["horse"]["direct_fp32"]["quality"]["occupancy"]=race.encode_array(
            race.np.zeros(race.SIZE**3//8,dtype=race.np.uint8))
        with self.assertRaisesRegex(ValueError,"Quality gate"):
            race.compare(saved,other)
        with self.assertRaises(ValueError):
            race.unpack(race.encode_array(race.np.zeros(2,dtype=race.np.uint8)),1024)
