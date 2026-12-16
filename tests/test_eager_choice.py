import tempfile
import unittest
from pathlib import Path
import torch
from metalport.compat import transform
from metalport import enable

CASE="""import torch as t
def choose(use, fn, x, state):
    if use:
        graph=t.cuda.CUDAGraph()
        with t.cuda.graph(graph):
            y=fn(x,state=state)
        graph.replay()
        return y
    else:
        return fn(x,state=state)
"""

OTHER="""import torch
def run(flag, operation, tensor):
    if not flag:
        return operation(tensor)
    handle=torch.cuda.CUDAGraph()
    with torch.cuda.graph(handle):
        output=operation(tensor)
    handle.replay()
    return output
"""


def compile_case(source,mode):
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)/'example.py'
        p.write_text(source)
        module={}
        code,events=transform(p,placement=mode)
        exec(code,module)
        return module,any(e['kind']=='adapter' for e in events)


class Eager(unittest.TestCase):
    def check(self,device):
        for mode in ('source','dynamic'):
            m,ok=compile_case(CASE,mode)
            alt,also=compile_case(OTHER,mode)
            self.assertTrue(ok and also)
            with tempfile.TemporaryDirectory() as tmp, enable(device,root=tmp,placement=mode) as active:
                def one(flag):
                    torch.manual_seed(220)
                    state=torch.zeros(13,device=device)
                    x=torch.arange(13,device=device).float()
                    def step(a,state):
                        state.add_(a*torch.rand_like(a))
                        return state
                    for _ in range(6):
                        r=m['choose'](flag,step,x,state)
                        self.assertIs(state,r)
                        self.assertEqual(state.device.type,device)
                    return state,torch.rand_like(state)
                expected=one(False)
                actual=one(True)
                self.assertTrue(all(torch.equal(a,b) for a,b in zip(expected,actual)))
                self.assertTrue(torch.equal(alt['run'](True,torch.sin,actual[0]),torch.sin(actual[0])))
                self.assertEqual(active.counts['cuda_graph/eager'],7)

    def test_cpu(self):
        self.check('cpu')

    @unittest.skipUnless(torch.backends.mps.is_available(),'MPS unavailable')
    def test_mps(self):
        self.check('mps')

    def test_unsafe(self):
        for src in (CASE.replace('return fn(x','return fn(state'),
                    CASE.replace('graph.replay()','graph.replay(); graph.replay()'),
                    CASE.replace('y=fn','state.zero_(); y=fn'),
                    CASE.replace('return y','return y.clone()'),
                    CASE.replace('y=fn','y=other'),
                    CASE.replace('state=state','state=state.clone()'),
                    CASE.replace('if use:', 'if use and x:'),
                    CASE.replace('choose(use','choose(t,use'),
                    CASE.replace('def choose','t=object()\ndef choose'),
                    OTHER.replace('return output','return tensor')):
            self.assertFalse(compile_case(src,'source')[1])
