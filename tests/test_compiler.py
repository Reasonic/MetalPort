import ast
import unittest
import torch

from metalport.cuda_binding import resolve
from metalport.runtime import Unsupported,session
from metalport.vector import Kernel
from metalport.vector_plan import translate
from validation.round71.fixtures import TRITON,PLANE,DECL,VOLUME,SINGLE


def parse(text):
    return translate(ast.parse(text).body[2])


class StaticLoops(unittest.TestCase):
    def test_unroll(self):
        for bounds,ticks in [('1,5',range(1,5)),('4,0,-1',range(4,0,-1)),
                             ('1,7,2',range(1,7,2)),('3',range(3))]:
            spec=parse(TRITON.replace('1,5',bounds))
            fn=Kernel(((spec,None),))
            with session('cpu'):
                x=torch.arange(17).float()*.125
                y=torch.full_like(x,torch.nan)
                fn[(2,)](x,y,17,16)
                ref=x
                for j in ticks:
                    ref=ref*x+j
                torch.testing.assert_close(y,ref,rtol=0,atol=0)
        self.assertTrue(parse(TRITON.replace('a=a*v+j','a+=v*j')))

    def test_loop_rejects(self):
        for change in ['0','1,1','-1','17','0,1,0','n','True','0,5,2.0','0,5,B','2**2']:
            with self.subTest(change=change),self.assertRaises(ValueError):
                parse(TRITON.replace('1,5',change))
        for old,new in [('static_range','range'),('for j','for n'),('for j','for i'),
                        ('a=a*v+j','j=a*v+j'),('a=a*v+j','a=tl.load(x+i,mask=m)'),
                        ('a=a*v+j','tl.store(y+i,v,mask=m)'),('a=a*v+j','a=tl.sum(v,axis=0)'),
                        ('a=a*v+j','break'),('a=a*v+j','x=v'),('a=a*v+j','m=v'),
                        ('y+i,a,','y+i,a+j,'),('a=a*v+j','a=tl.unknown(v)')]:
            with self.subTest(change=new),self.assertRaises(ValueError):
                parse(TRITON.replace(old,new))


class RectangularBindings(unittest.TestCase):
    def test_bad_geometry(self):
        for old,new in [('x.size(1)','y.size(1)'),('x.size(1)','x.size(0)'),
                        ('x.size(1)','x.size(2)'),('16,8','64,32'),('16,8','0,8'),
                        ('cols+15','cols+16'),('rows+7','cols+7'),(')/16',' )/8'),
                        ('grid,block','block,grid'),('block>>>','block,0,stream>>>'),
                        ('y.data_ptr','x.data_ptr'),('cols,rows','rows,cols'),('return out','return x'),
                        ('z[i]','z[col*h+row]'),('x.size(0)','x.stride(0)')]:
            self.assertIn(old,PLANE)
            with self.subTest(change=new),self.assertRaises(Unsupported):
                resolve(DECL,PLANE.replace(old,new),['combine'],{})
        for old,new in [('threads.y-1','threads.x-1'),('/threads.z','/threads.y'),
                        ('8,4,2','1,1,65'),('int h','int d'),('d,h,w','w,h,d')]:
            with self.subTest(change=new),self.assertRaises(Unsupported):
                resolve(SINGLE,VOLUME.replace(old,new),['transform'],{})

    @unittest.skipUnless(torch.backends.mps.is_available(),'MPS required')
    def test_bad_inputs(self):
        wrapper=resolve(DECL,PLANE,['combine'],{}).combine
        with session('mps'):
            x=torch.ones(7,11,device='mps')
            for y in (x.T.contiguous(),x.cpu(),x.half(),x[1:],x.flatten(),x.unsqueeze(0)):
                with self.assertRaises(Unsupported):
                    wrapper(x,y)
            for y in (x.T,x[:0],x.unsqueeze(0),torch.empty(65535*8+1,1,device='mps')):
                with self.assertRaises(Unsupported):
                    wrapper(y,y)
            out=wrapper(x,x)
            self.assertTrue(torch.equal(out,x*.5))
            self.assertNotEqual(out.data_ptr(),x.data_ptr())


@unittest.skipUnless(torch.backends.mps.is_available(),'MPS required')
class VectorMetal(unittest.TestCase):
    def test_fused_and_view_paths(self):
        spec=parse(TRITON)
        op=Kernel(((spec,None),))
        with session('mps') as counts:
            for dtype in (torch.float32,torch.float16,torch.bfloat16):
                for offset in (0,3):
                    x=(torch.arange(1031,device='mps').float()/1031).to(dtype)
                    pad=torch.full((len(x)+offset+3,),-9.,device='mps',dtype=dtype)
                    dst=pad[offset:-3]
                    op[(9,)](x,dst,len(x),128)
                    initial=x.float().cpu()
                    ref=initial
                    for i in range(1,5):
                        ref=ref*initial+i
                    torch.testing.assert_close(dst.cpu(),ref.to(dtype),rtol=0,atol=0)
                    self.assertTrue((pad[-3:]==-9).all())
                    self.assertTrue((pad[:offset]==-9).all())
            self.assertEqual(counts['triton.pointwise/metal'],2)
            self.assertEqual(counts['triton.pointwise/torch'],4)
