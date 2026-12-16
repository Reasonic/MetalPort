import ast
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from metalport.compat import prepare, transform
from metalport.cuda_binding import resolve
from metalport.cuda_subset import lower
from metalport.cupy_plan import _source_literals
from metalport.runtime import session, Unsupported
from validation.round118.kernels import HERE, sources


@unittest.skipUnless(importlib.util.find_spec('pycparser'), 'optional CUDA parser')
class GridCoverage(unittest.TestCase):
    def setUp(self):
        values=sources()
        self.kernel=values['KERNEL']
        self.host=values['CUDA']
        self.cpp=values['CPP']

    def test_stride_variations(self):
        first='int i = threadIdx.x + blockDim.x * blockIdx.x;'
        code=self.kernel.replace(first,'').replace('while (i < n)',f'for ({first} i < n; i += step)').replace('i += step;','')
        for source in (code,self.kernel,self.kernel.replace('i += step','i = step + i'),
                       self.kernel.replace('i += step','i = i + step')):
            self.assertTrue(lower(source,'blend').grid_stride)
        for old,new in [('i += step','i += n'),('i += step','i = step + n'),('i += step','continue'),
                        ('i += step','i = i + step + 1'),('i += step','step += i'),('int i','const int i'),
                        ('gridDim.x','blockDim.x'),('blockDim.x;','blockDim.y;'),('i < n','i <= n'),
                        ('out[i]','out[step]'),('float z','return; float z'),('x[i]','x[step]'),
                        ('int step','int i'),('i += step','i += step; i += step')]:
            self.assertIn(old,self.kernel)
            self.assertIsNone(lower(self.kernel.replace(old,new),'blend'),new)

    def test_fixed_launch(self):
        def build(code,host):
            return resolve(self.cpp,code+host,['distance'],{})
        self.assertTrue(callable(build(self.kernel,self.host).distance))
        named=self.host.replace('blend<<<3,128','constexpr int threads=128; blend<<<3,threads')
        self.assertTrue(callable(build(self.kernel,named).distance))
        for dim in ('0,128','3,0','-1,128','3,1025','3,128,1','30000000,128','3,n','n,128'):
            with self.assertRaises(Unsupported):
                build(self.kernel,self.host.replace('3,128',dim))
        once=self.kernel.replace('while','if').replace('i += step;','').replace(
            'const int step = gridDim.x * blockDim.x;','')
        self.assertFalse(lower(once,'blend').grid_stride)
        with self.assertRaises(Unsupported):
            build(once,self.host)

    def test_literal_shadowing(self):
        text="K='literal'\n"
        self.assertEqual(set(_source_literals(ast.parse(text))),{'K'})
        for change in ("K='other'",'del K','from a import *','def f(K): pass',
                       'import a as K','def K(): pass','match a:\n    case K: pass'):
            self.assertFalse(_source_literals(ast.parse(text+change)))


class TiledCoverage(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path=Path(tmp.name)/'unseen.py'
        self.code=(HERE/'tiles118.py').read_text()

    def test_ragged(self):
        for text in (self.code,self.code.replace('tl.range(','range(0, '),
                     self.code.replace('tl.cdiv(n, B)','0, n, B').replace('tile * B','tile')):
            self.path.write_text(text)
            self.assertEqual(prepare(self.path)['review_count'],0)
            with session('cpu'):
                scope={}
                exec(transform(self.path)[0],scope)
                x=torch.arange(30.).view(3,10)[:,:9]
                y=x+1
                out=torch.empty_like(x)
                fn=scope['tiled'][lambda m:(3,)]
                fn(x,10,y,9,out,9,9,4)
                torch.testing.assert_close(out,x*.5+1)
                with self.assertRaises(Unsupported):
                    fn(x,10,y,9,x,10,9,4)

    def test_mutations(self):
        for old,new in [('tl.range(','tl.range(1,'),('tl.cdiv(n, B)','n // B'),
                        ('tile * B','tile'),('tile * B','tile * sy'),('idx < n','idx <= n'),
                        ('a - b','a - tile'),('a - b','delta - b'),('out + idx','out + idx + 1'),
                        ('tl.range(tl.cdiv(n, B))','tl.range(tl.cdiv(n, B), num_stages=2)')]:
            self.assertIn(old,self.code)
            self.path.write_text(self.code.replace(old,new))
            self.assertGreater(prepare(self.path)['review_count'],0,new)


UPDATE='''import triton
import triton.language as tl

@triton.jit
def update(matrix, pitch, k, width, B: tl.constexpr, stride: tl.constexpr=1):
    row = tl.program_id(0)
    matrix += row * pitch
    value = tl.load(k)
    for base in tl.range(0, width, B):
        index = base + tl.arange(0, B)
        dest = matrix + index.to(tl.int64) * stride
        a = tl.load(dest, mask=index < width)
        tl.store(dest, a + value, mask=index < width)
'''


class InPlaceRows(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path=Path(tmp.name)/'update.py'

    def kernel(self,code=UPDATE):
        self.path.write_text(code)
        self.assertEqual(prepare(self.path)['review_count'],0)
        scope={}
        exec(transform(self.path)[0],scope)
        return scope['update']

    def test_binary_updates(self):
        with session('cpu'):
            for op,ref in (('+',torch.add),('-',torch.sub),('*',torch.mul)):
                kernel=self.kernel(UPDATE.replace('a + value',f'a {op} value'))
                x=torch.arange(56.).reshape(4,14)
                want=x.clone()
                s=torch.tensor([-2.])
                want[:,2:12:2]=ref(want[:,2:12:2],s)
                kernel[lambda meta:(4,)](x[:,2:12:2],14,s,5,B=4,stride=2)
                self.assertTrue(torch.equal(x,want))

    def test_invalid_launch_preserves_input(self):
        with session('cpu'):
            kernel=self.kernel()
            x=torch.arange(56.).reshape(4,14)
            s=torch.tensor([.25])
            for grid,pitch,k,w,b,c in ((3,14,s,5,4,2),(4,13,s,5,4,2),(4,14,x[0,0],5,4,2),
                                       (4,14,s,5,4,1),(4,14,s,4,4,2),(4,14,s,5,3,2),
                                       (4,14,s.half(),5,4,2),(4,14,s.repeat(2),5,4,2)):
                with self.assertRaises(Unsupported):
                    kernel[(grid,)](x[:,2:12:2],pitch,k,w,b,c)
                self.assertTrue(torch.equal(x,torch.arange(56.).reshape(4,14)))

    def test_reject_address_changes(self):
        for old,new in [('tl.load(k)','tl.load(matrix)'),('index < width','index <= width'),
                        ('store(dest','store(dest+1'),('tl.int64','tl.int16'),
                        ('a + value','value - a'),('tl.constexpr=1','tl.constexpr=0'),
                        ('tl.range(0','tl.range(1'),('row * pitch','row * stride')]:
            self.assertIn(old,UPDATE)
            self.path.write_text(UPDATE.replace(old,new))
            self.assertGreater(prepare(self.path)['review_count'],0)
