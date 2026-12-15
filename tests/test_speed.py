"""CPU checks for scoped placement, operator selection and shader arithmetic."""
import ctypes
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import torch

import metalport
from metalport.compat import run_script
from metalport.motion import _shifted, _tiled
from metalport.metal_candidates import MetalChoices, _CANDIDATES, _correlation
from metalport.runtime import Adapter, Unsupported


class SourcePlacement(unittest.TestCase):
    def run_code(self, code):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"infer.py"
            path.write_text("import torch as t\n"+code)
            return run_script(path, [], "cpu", placement="source")

    def test_placement(self):
        result = self.run_code("""
from torch import device as where
assert t.device("cuda").type=="cpu"
opts = dict(device="cuda:0")
x = t.ones(3,2,**opts)
m = t.nn.Linear(2,3,device="cuda").eval().cuda(0)
assert m(x.cuda(device=where("cuda"))).shape == (3,3)
assert m.to(device="cuda") is m
assert x.to(0).device.type == 'cpu'
assert x.to("cuda",dtype=t.float64).dtype == t.float64
assert x.to(dtype=t.float16).dtype == t.float16
assert t.empty(2,device='meta').device.type == 'meta'
""")
        self.assertEqual(result["placement"], "source")
        self.assertEqual(result["calls"]["to"], 2)
        self.assertGreaterEqual(result["calls"]["tensor.cuda"], 1)

    def test_ordinary_functions_and_nested_calls(self):
        report = self.run_code("""
log = []
class Example:
    def cuda(self, fn, **kw):
        log.append(fn)
        assert kw['device']=='cuda'
        return t.ones(2,device='cuda').to('cuda')
def create():
    log.append('called')
    return Example()
assert create().cuda('ok',device='cuda').device.type=='cpu'
assert log==['called','ok']
""")
        self.assertEqual(report["calls"]["device_kwarg"],1)
        self.assertEqual(report["calls"]["to"],1)

    def test_grid_sample_route(self):
        report = self.run_code("""
from torch.nn.functional import grid_sample as sample
x = t.arange(4.).reshape(1,1,2,2)
g = t.tensor([[[[-2.,-1.],[1.5,1.8]]]])
assert sample(input=x,grid=g,padding_mode="border",align_corners=True).tolist()==[[[[0.,3.]]]]
assert sample(x,g,"nearest","zeros",False).sum()==0
""")
        self.assertNotIn("grid_sample/border",report["calls"])
        self.assertTrue(any(e["action"]=="torch.nn.functional.grid_sample"
                            for e in report["files"]["infer.py"]))

    def test_reject_and_restore(self):
        for call in ("t.ones(1).cuda(2)", "t.device('cuda',1)", "t.zeros(1,device='cuda:1')"):
            with self.assertRaises(Unsupported):
                self.run_code(call)
            self.assertTrue(torch.is_grad_enabled())
            self.assertEqual(torch.device("cuda").type, "cuda")
        with self.assertRaises(ValueError):
            metalport.enable("cpu",placement="source")
        with self.assertRaises(ValueError):
            metalport.enable("cpu",placement="guess")
        with self.assertRaises(ValueError):
            metalport.enable("cpu",tune_metal=True)

    def test_no_global_interception(self):
        with tempfile.TemporaryDirectory() as tmp:
            with metalport.enable("cpu",root=tmp,placement="source"):
                self.assertEqual(torch.device("cuda").type, "cuda")

    def test_unpack_does_not_capture_forward(self):
        report = self.run_code("""
def forward(x):
    return x + 1
y = forward(**{"x":t.zeros(1,device="cuda")})
assert y.item()==1
""")
        self.assertEqual(report["calls"], {"device_kwarg":1})

    def test_example(self):
        example = Path(__file__).resolve().parents[1]/"examples/compat/inference.py"
        try:
            report = run_script(example, ["--tokens","19"], "cpu", placement="source")
            self.assertEqual(report["calls"]["flash_attn_func/sdpa"], 1)
            self.assertEqual(report["calls"]["synchronize"], 1)
        finally:
            import sys
            sys.modules.pop("network",None)


class Decisions(unittest.TestCase):
    def test_default_no_gpu(self):
        with self.assertRaises(Unsupported):
            _correlation(torch.ones(1,1,2,2),torch.ones(1,1,2,2),1,1,1)

    def test_wrong_answer_and_exception(self):
        default = Adapter("ref",torch.clone)
        x = torch.ones(4)
        def broken(t):
            raise Unsupported("bad shape")
        for fn in (lambda t: t+1, lambda t:t.double(), lambda t:t*float("nan"),broken):
            with patch.dict(_CANDIDATES, fake=Adapter("trial",fn)):
                choices = MetalChoices()
                self.assertIs(choices.choose("fake",default,(x,)),default)
                self.assertEqual(choices.reports[0]["selected"],"ref")
                json.dumps(choices.reports,allow_nan=False)

    def test_cache_scope_and_limit(self):
        default = Adapter("ref",lambda t,d:t)
        candidate = Adapter("trial",lambda t,d:t)
        choices = MetalChoices(limit=3)
        x = torch.ones(2,2)
        with patch.dict(_CANDIDATES, fake=candidate), patch("metalport.metal_candidates.select") as select:
            select.return_value = {"selected":"trial"}
            self.assertIs(choices.choose("fake",default,(x,1)),candidate)
            self.assertIs(choices.choose("fake",default,(x.clone(),1)),candidate)
            select.assert_called_once()
            self.assertEqual(select.call_args.kwargs["min_speedup"],1.05)
            select.return_value = {"selected":"ref"}
            for args in ((x.T,1),(x,2),(x[:1],1)):
                self.assertIs(choices.choose("fake",default,args),default)
            self.assertEqual(select.call_count,3)
            self.assertEqual(len(choices.cache),3)
            self.assertIs(choices.choose("unknown",default,(x,1)),default)


@unittest.skipUnless(shutil.which("clang++"), "Optional CPU shader arithmetic check needs clang++")
class MotionArithmetic(unittest.TestCase):
    """Run the actual function bodies as scalar C++. Does not test Metal compilation."""
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        src = Path(metalport.__file__).with_name("motion.metal").read_text()
        src = src.replace("#include <metal_stdlib>", "#include <cmath>\nusing uint=unsigned;")
        src = src.replace("using namespace metal;", "using std::fma;")
        src = src.replace("kernel ", "").replace("device ", "").replace("constant ", "const ")
        src = src.replace("[[thread_position_in_grid]]", "")
        src += """
extern "C" void corr(float* out, float* a, float* b, int c, int h, int w,
                     int r, int s, int d, int count) {
    for(int i=0;i<count;++i) correlation_nchw(out,a,b,c,h,w,r,s,d,i);
}
extern "C" void sep(float* out, float* img, float* v, float* u, int c, int h,
                    int w, int kh, int kw, int count) {
    for(int i=0;i<count;++i) separable_nchw(out,img,v,u,c,h,w,kh,kw,i);
}
"""
        dest = str(Path(temp.name)/"arithmetic.so")
        subprocess.run(["clang++","-x","c++","-std=c++17","-O2","-shared","-fPIC","-","-o",dest],
                       input=src,text=True,check=True)
        cls.library = ctypes.CDLL(dest)

    def check(self, expected, fn, inputs, params):
        result = torch.full_like(expected,torch.nan,memory_format=torch.contiguous_format)
        fn.argtypes = [ctypes.c_void_p]*(1+len(inputs))+[ctypes.c_int]*(len(params)+1)
        fn.restype = None
        fn(result.data_ptr(),*(x.data_ptr() for x in inputs),*params,result.numel())
        torch.testing.assert_close(result,expected,rtol=1e-5,atol=2e-5)

    def test_correlation(self):
        gen = torch.Generator().manual_seed(108)
        for c,h,w,r,s,d in [(1,1,1,0,1,1),(7,11,17,4,1,1),(8,7,9,3,2,2),
                             (32,7,8,10,1,2),(3,11,13,3,2,1),(196,7,16,4,1,1)]:
            a,b = torch.randn(2,2,c,h,w,generator=gen)
            self.check(_shifted(a,b,r,s,d),self.library.corr,(a,b),(c,h,w,r,s,d))

    def test_separable(self):
        gen = torch.Generator().manual_seed(109)
        for c,h,w,kh,kw in [(3,1,1,1,1),(2,7,11,3,5),(3,5,9,51,51)]:
            image = torch.randn(2,c,h+kh-1,w+kw-1,generator=gen)
            v = torch.randn(2,kh,h,w,generator=gen).softmax(1)
            u = torch.randn(2,kw,h,w,generator=gen).softmax(1)
            self.check(_tiled(image,v,u),self.library.sep,(image,v,u),(c,h,w,kh,kw))
