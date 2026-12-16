import tempfile
from pathlib import Path
import unittest

import torch
from metalport.attention import flash_attn_func, flash_attn_qkvpacked_func
from metalport.audit import audit, inspect_source
from metalport.runtime import Adapter, Unsupported, session, benchmark
from metalport.scan import selective_scan_fn


class Audit(unittest.TestCase):
    def test_review(self):
        text = """import torch as th
from triton import jit
from flash_attn import flash_attn_varlen_unknown
x.cuda(1)
th.cuda.synchronize()
"""
        rows, out = inspect_source(text)
        self.assertEqual(out, text)
        self.assertEqual([r["line"] for r in rows], [2,3,4,5])

    def test_conservative_edits(self):
        text = """# x.cuda()
from flash_attn import flash_attn_func as fn
s = 'x.cuda()'
é = torch.zeros(4, device='cuda').cuda()
a = x.to("cuda:1")
"""
        rows, out = inspect_source(text)
        self.assertIn('from metalport.attention import flash_attn_func as fn', out)
        self.assertIn('é = torch.zeros(4, device="mps").to("mps")', out)
        self.assertIn('x.to("cuda:1")', out)
        self.assertIn("# x.cuda()", out)
        self.assertEqual(inspect_source(out)[1], out)
        self.assertEqual(len(rows), 4)

    def test_no_execution(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            file = folder/"test.py"
            source = "raise RuntimeError()\nx.cuda()\n"
            file.write_text(source)
            (folder/"other.py").write_text("def invalid:")
            (folder/"kernel.cu").write_text("")
            report, diff = audit(folder)
            self.assertEqual(file.read_text(), source)
            self.assertIn('+x.to("mps")', diff)
            self.assertEqual({f["kind"] for f in report["findings"]}, {"device", "native", "parse"})


class Ops(unittest.TestCase):
    def test_suffix(self):
        q = torch.ones(1,2,1,1)
        k = torch.ones(1,4,1,1)
        v = torch.arange(4.).reshape_as(k)
        with session("cpu") as counts:
            y = flash_attn_func(q,k,v,causal=True)
            torch.testing.assert_close(y.flatten(),torch.tensor([1.,1.5]))
            self.assertEqual(counts["flash_attn_func/sdpa"],1)

    def test_packed(self):
        x = torch.randn(2,19,3,4,5)
        with session("cpu"):
            torch.testing.assert_close(flash_attn_qkvpacked_func(x),flash_attn_func(*x.unbind(2)))

    def test_strict(self):
        q = torch.randn(1,4,2,4)
        with self.assertRaises(Unsupported):
            flash_attn_func(q,q,q)
        with session("cpu"):
            for options in [dict(dropout_p=.5),dict(window_size=(-2,2)),dict(return_attn_probs=True)]:
                with self.assertRaises(Unsupported):
                    flash_attn_func(q,q,q,**options)
            with self.assertRaises(Unsupported):
                flash_attn_func(q,q[:,:2],q,causal=True)
            with self.assertRaises(Unsupported):
                flash_attn_func(q[:,:,:1],q,q)

    def test_nested_overrides_and_output_check(self):
        q = torch.randn(1,2,1,4)
        with session("cpu") as counts:
            with session("cpu", {"flash_attn_func": Adapter("broken", lambda x,*args:x[:,:1])}):
                with self.assertRaises(RuntimeError):
                    flash_attn_func(q,q,q)
            flash_attn_func(q,q,q)
            self.assertEqual(counts["flash_attn_func/sdpa"],1)

    def test_known_scan(self):
        x = torch.ones(1,6,3)
        bc = torch.ones(1,2,2,3)
        with session("cpu"):
            args = (x,x*0,torch.zeros(6,2),bc,bc,torch.ones(6))
            y = selective_scan_fn(*args,delta_bias=torch.zeros(6),delta_softplus=True)
            expected = 1 + 2*torch.log(torch.tensor(2.))*torch.arange(1,4)
            torch.testing.assert_close(y,expected.expand_as(x))
            y,state=selective_scan_fn(*args,delta_bias=torch.zeros(6),delta_softplus=True,return_last_state=True)
            torch.testing.assert_close(y,expected.expand_as(x))
            torch.testing.assert_close(state,torch.full((1,6,2),3*torch.log(torch.tensor(2.)).item()))
            with self.assertRaises(Unsupported):
                selective_scan_fn(*args,delta_bias=torch.zeros(5),delta_softplus=True,return_last_state=True)

    def test_benchmark(self):
        with self.assertRaises(ValueError):
            benchmark(lambda: torch.tensor(float("nan")), "cpu")
        _, r = benchmark(lambda: torch.tensor(1.),"cpu",3)
        self.assertEqual(len(r["warm_ms"]),3)


class TraceTest(unittest.TestCase):
    def test_trace(self):
        from metalport.trace import Trace
        with Trace() as trace:
            x = torch.ones(3) + 1
        self.assertEqual(trace.report()["ops"]["cpu"]["aten.add.Tensor"], 1)
        self.assertEqual(trace.report()["mixed_device_calls"], {})
        self.assertTrue(torch.equal(x, torch.full((3,), 2.0)))
