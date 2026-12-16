import importlib.util
from pathlib import Path
import tempfile
import unittest

import torch
from metalport.compat import prepare,transform
from metalport.cuda_subset import lower,metal
from metalport.runtime import session,Unsupported
from validation.round106.fixtures import TRITON,CUDA


class TerminalReturns(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec('pycparser'),'optional CUDA parser')
    def test_cuda_paths(self):
        plan=lower(CUDA,'clip')
        self.assertEqual(metal(plan).count('?'),2)
        full=CUDA.replace('return; }','} else')
        self.assertEqual(lower(full,'clip'),plan)
        for old,new in [('dst[i]=0.0f; return;', 'return;'),('dst[i]=v;',''),
                        ('dst[i]=6.0f; return;', 'dst[i]=6.0f;'),
                        ('dst[i]=6.0f;', 'dst[i+1]=6.0f;'),
                        ('dst[i]=0.0f;', 'dst[i]=src[i-1];'),
                        ('dst[i]=v;', 'src[i]=v;'),('return; }','return v; }'),
                        ('dst[i]=0.0f;', '__syncthreads(); dst[i]=0.0f;'),
                        ('v>6.0f','src[n]>6.0f'),('dst[i]=6.0f;', 'dst[i]+=6.0f;')]:
            with self.subTest(new=new):
                self.assertIsNone(lower(CUDA.replace(old,new),'clip'))

    @unittest.skipUnless(importlib.util.find_spec('pycparser'),'optional CUDA parser')
    def test_grid_stride_cannot_skip_future_elements(self):
        loop=CUDA.replace('if(i>=n) return;', 'for(;i<n;i+=gridDim.x*blockDim.x){')+'}'
        self.assertIsNotNone(lower(loop.replace('return; }','} else'),'clip'))
        self.assertIsNone(lower(loop,'clip'))

    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path=Path(tmp.name)/'variants.py'

    def compiled(self,source):
        self.path.write_text(source)
        self.assertEqual(prepare(self.path)['review_count'],0)
        env={}
        exec(transform(self.path)[0],env)
        return env['choose']

    def test_triton_uniform_guards(self):
        with session('cpu'):
            x=torch.arange(-4.,11.)
            for cond in ('CAP','not CAP'):
                kernel=self.compiled(TRITON.replace('not CAP',cond))
                for flag in (True,False):
                    out=x.new_full(x.shape,-1)
                    kernel[(1,)](x,out,15,16,flag)
                    expected=x.relu() if flag==(cond=='CAP') else x.clamp(0,6)
                    self.assertTrue(torch.equal(out,expected))
                with self.assertRaises(Unsupported):
                    kernel[(1,)](x,out,15,16,2)

    def test_bad_specializations(self):
        for old,new in [('not CAP','n'),('not CAP','x'),('return','return z'),
                        ('return',''),('not CAP','mask'),('not CAP','not B')]:
            self.path.write_text(TRITON.replace(old,new))
            self.assertGreater(prepare(self.path)['review_count'],0)
        with session('cpu'):
            for new in ('src+off,y','dst+off+1,y','dst+off,tl.load(src+off+1)'):
                fn=self.compiled(TRITON.replace('dst+off,y',new))
                x=torch.arange(-4.,11.)
                out=torch.full_like(x,-7.)
                with self.assertRaises(Unsupported):
                    fn[(1,)](x,out,15,16,True)
                self.assertTrue((out==-7.).all())
                fn[(1,)](x,out,15,16,False)
                self.assertTrue(torch.equal(out,x.relu()))
