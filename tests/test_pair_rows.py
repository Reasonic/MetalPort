import tempfile
from pathlib import Path
import unittest

import torch
import metalport
from metalport.compat import prepare,transform
from metalport.runtime import Unsupported
from metalport.pair_rows import rotate_halves


def program():
    # A different pair mapping and different source identifiers. The first
    # head group holds a reflection and the second multiplies by the conjugate.
    header="""import triton
import triton.language as tl
@triton.jit
def map_heads(A,B,P,ra,rb,sa,sb,sp,N,L,alpha,D:tl.constexpr,H:tl.constexpr,G:tl.constexpr,W:tl.constexpr):
    i=tl.program_id(0).to(tl.int64)
    j=tl.program_id(1)
    row=i//N
    col=i%N
    if row>=L or col>=N:
        return
    flat=row*N+col
    left=A+flat*ra
    right=B+flat*rb
    phase=col*sp
    for start in tl.static_range(0,D,W):
        lane=start+tl.arange(0,W)
        live=lane<D
        pair=lane[:,None]*2+tl.arange(0,2)[None,:]
        weight=tl.load(P+phase+pair,mask=live[:,None],other=0.0)
        c,s=tl.split(weight)
        s=s*alpha
"""
    def arm(group,stride,base,suffix,real,imag):
        return f"""        if j<{group}:
            ptr{suffix}={base}+j*{stride}
            u{suffix}=tl.load(ptr{suffix}+lane*2,mask=live,other=0.0)
            v{suffix}=tl.load(ptr{suffix}+lane*2+1,mask=live,other=0.0)
            a{suffix}=tl.math.fma({real})
            b{suffix}=tl.math.fma({imag})
            tl.store(ptr{suffix}+lane*2,a{suffix},mask=live)
            tl.store(ptr{suffix}+lane*2+1,b{suffix},mask=live)
"""
    return header+arm('H','sa','left','0','u0,c,v0*s','u0,s,-(v0*c)')+arm(
        'G','sb','right','1','u1,c,v1*s','v1,c,-(u1*s)')


class PairRows(unittest.TestCase):
    def test_structural_guards(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/'check.py'
            s=program()
            p.write_text(s)
            self.assertEqual(prepare(p)['review_count'],0)
            for old,new in [('i%N','i//N'),('lane<D','lane<=D'),('W):','W+1):'),
                            ('j*sb','j*sa'),('j<H','j<=H'),('u0,c,v0*s','u0,c,v1*s'),
                            ('ptr1+lane*2+1,b1','ptr1+lane*2,b1'),('s=s*alpha','s=c*alpha'),
                            ('tl.split(weight)','tl.split(c)'),('j<G','j<H')]:
                self.assertIn(old,s)
                p.write_text(s.replace(old,new,1))
                self.assertGreater(prepare(p)['review_count'],0)

    @unittest.skipUnless(torch.backends.mps.is_available(),'MPS')
    def test_independent_formulas(self):
        with tempfile.TemporaryDirectory() as folder,metalport.enable('mps'):
            p=Path(folder)/'check.py'
            p.write_text(program())
            env={}
            exec(transform(p)[0],env)
            q=torch.rand((2,3,4,34),device='mps')
            k=torch.rand((2,3,2,34),device='mps')
            t=torch.rand((3,17,2),device='mps')
            c=t[:,None,:,0]
            s=t[:,None,:,1]*.5
            a,b=q[...,::2],q[...,1::2]
            x,y=k[...,::2],k[...,1::2]
            left=torch.stack((a*c+b*s,a*s-b*c),-1).flatten(-2)
            right=torch.stack((x*c+y*s,y*c-x*s),-1).flatten(-2)
            args=(q,k,t,136,68,34,34,34,3,2,.5,17,4,2,8)
            fn=env['map_heads']
            for grid in [(6,3),(5,4),(6,5),(6,4,1)]:
                with self.assertRaises(Unsupported):
                    fn[grid](*args)
            fn[(6,4)](*args)
            torch.testing.assert_close(q,left)
            torch.testing.assert_close(k,right)

    @unittest.skipUnless(torch.backends.mps.is_available(),'MPS')
    def test_halves(self):
        with metalport.enable('mps'):
            for batch in (1,2):
                q=torch.randn((2,3,11,26),device='mps')
                k=torch.randn((2,1,11,26),device='mps')
                c,s=(torch.randn((batch,11,30),device='mps')[:,:,2:-2] for _ in range(2))
                for x,y in zip((q,k),rotate_halves(q,k,c,s)):
                    a,b=x.chunk(2,-1)
                    expected=x*c[:,None]+torch.cat((-b,a),-1)*s[:,None]
                    torch.testing.assert_close(y,expected,atol=0,rtol=0)
                    self.assertNotEqual(y.data_ptr(),x.data_ptr())
            for args in ((q,k,c[:,:5],s),(q,k.half(),c,s),(q,k,c,s.cpu()),(q[...,:25],k,c,s)):
                with self.assertRaises(Unsupported):
                    rotate_halves(*args)

    @unittest.skipUnless(torch.backends.mps.is_available(),'MPS')
    def test_section_branches(self):
        from metalport.pair_rows import SectionPairs
        names=tuple('abcdefghijklmnop')
        op=SectionPairs((names,(True,False,False,True),(False,True,True,False)))
        with metalport.enable('mps'):
            c=torch.zeros((3,2,3,10),device='mps')
            s=torch.ones_like(c)
            s[1]*=2
            s[2]*=3
            expected=torch.tensor([1.,1.,2.,3.,3.],device='mps')
            for reverse in (False,True):
                x=torch.ones((2,3,2,10),device='mps')
                y=torch.ones((2,3,3,10),device='mps')
                op[(6,)](x,y,c,s,3,2,2,3,10,2,4,16,2,1,4,reverse)
                target=torch.cat((-expected,expected))*(-1 if reverse else 1)
                torch.testing.assert_close(x,target.expand_as(x))
                torch.testing.assert_close(y,-target.expand_as(y))

    @unittest.skipUnless(torch.backends.mps.is_available(),'MPS')
    def test_section_guards(self):
        from metalport.pair_rows import SectionPairs
        signs=(True,False,True,False)
        op=SectionPairs((tuple('abcdefghijklmnop'),signs,signs))
        with metalport.enable('mps'):
            c=torch.zeros((3,2,3,10),device='mps')
            s=torch.ones_like(c)
            x=torch.ones((2,3,2,10),device='mps')
            y=x.clone()
            args=[x,y,c,s,3,2,2,2,10,2,2,16,2,1,2,False]
            for i,v in [(0,y),(1,x.half()),(2,c[:,0]),(3,c),(4,4),(8,9),(9,3),(11,8),
                        (12,-1),(13,4),(14,4),(15,0)]:
                with self.assertRaises(Unsupported):
                    op[(6,)](*args[:i],v,*args[i+1:])
            self.assertTrue((x==1).all() and (y==1).all())
