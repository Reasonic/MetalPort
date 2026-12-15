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
        # A local benchmark is tied to a source digest and is not distributed.
        # Build deterministic unit-test inputs without persisting fake timings.
        protocol = race.protocol()
        mask = race.encode_array(race.np.ones(race.SIZE**3//8,dtype=race.np.uint8))
        rgb = race.encode_array(race.np.zeros(16**3*3,dtype="<f4"))
        def row(mode):
            calls = {"flash_attn_func/sdpa":32}
            if mode=="fused_mixed":
                calls["triplane_project/separable"] = 1
            sample = dict(encoder=1.,density=2.,mesh_color=3.,total=6.)
            return dict(calls=calls, samples=[sample.copy() for _ in range(protocol["repeats"])],
                        quality=dict(mode=mode,occupancy=mask,rgb=rgb,components=1,faces=12))
        rows = {case:{mode:row(mode) for mode in race.MODES} for case in race.INPUTS}
        saved = dict(host=dict(backend="mps",torch=protocol["torch"],gpu="test fixture"),
                     protocol=protocol,rows=rows)
        self.assertEqual(paired.summarize(protocol,rows)["horse"]["direct_fp32"]["total"],6.)
        other=copy.deepcopy(saved)
        with self.assertRaises(ValueError):
            race.compare(saved,other)
        other["host"].update(backend="cuda",gpu="test fixture")
        stale=copy.deepcopy(saved)
        stale["protocol"]["source"]="older build"
        with self.assertRaisesRegex(ValueError,"same runner"):
            race.compare(stale,other)
        result=race.compare(saved,other)
        self.assertEqual(result["ratios"]["fused_mixed"]["candidate_speedup"],1.)
        other["rows"]["horse"]["direct_fp32"]["quality"]["occupancy"]=race.encode_array(
            race.np.zeros(race.SIZE**3//8,dtype=race.np.uint8))
        with self.assertRaisesRegex(ValueError,"Quality gate"):
            race.compare(saved,other)
        with self.assertRaises(ValueError):
            race.unpack(race.encode_array(race.np.zeros(2,dtype=race.np.uint8)),1024)
