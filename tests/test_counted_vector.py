from pathlib import Path
import tempfile
import unittest

import torch

from metalport.compat import prepare,transform
from metalport.runtime import Unsupported,session
from validation.round91.fixtures import TRITON


def compile_fixture(source=TRITON,*,reject=False):
    with tempfile.TemporaryDirectory() as d:
        path=Path(d)/'kernel.py'
        path.write_text(source)
        if reject:
            return prepare(path)['review_count']
        scope={}
        exec(transform(path)[0],scope)
        return scope


class CountedLoops(unittest.TestCase):
    def test_all_stops_and_keyword_order(self):
        module=compile_fixture()
        with session('cpu'):
            for dtype in [torch.float32,torch.float16,torch.bfloat16]:
                x=torch.arange(-11,12).to(dtype)*.125
                y=torch.empty_like(x)
                for count in [16,*range(1,17),2]:
                    ref=x.float()
                    for _ in range(count):
                        ref=ref*.5+x.float()
                    module['relax'][lambda meta: (2,) if meta['STEPS']==count else (99,)](
                        x,y,len(x),STEPS=count,B=16)
                    torch.testing.assert_close(y,ref.to(dtype),rtol=0,atol=0)
                    if count>1:
                        ref=x.float()
                        for j in range(1,count,2):
                            ref=ref+x.float()*.25 if j%4==1 else ref*.5-x.float()
                        module['zigzag'][(2,)](x,y,len(x),count,16)
                        torch.testing.assert_close(y,ref.to(dtype),rtol=0,atol=0)

    def test_invalid_stop_before_grid_or_store(self):
        fn=compile_fixture()['zigzag']
        def bad_grid(meta):
            self.fail('Unproved specialization reached the grid')
        with session('cpu'):
            x=torch.ones(9)
            y=torch.full_like(x,-29.)
            for count in (1,0,-1,17,True,2.,'2',None,torch.tensor(3),10**100):
                with self.subTest(count=count),self.assertRaises(Unsupported):
                    fn[bad_grid](x,y,9,count,16)
            for grid,dest in [((2,),y),((1,),x)]:
                with self.assertRaises(Unsupported):
                    fn[grid](x,dest,9,4,16)
            self.assertTrue((y==-29).all() and (x==1).all())

    def test_partial_table_is_fail_closed(self):
        module=compile_fixture(TRITON.replace('r=r*0.5+v','if j==3:\n            r=tl.invalid(v)\n        else:\n            r=r+v'))
        with session('cpu'):
            x=torch.ones(7)
            y=torch.zeros_like(x)
            for count in (3,4,16,1):
                if count>=4:
                    y.fill_(-11.)
                    with self.assertRaises(Unsupported):
                        module['relax'][(1,)](x,y,len(x),8,count)
                    self.assertTrue((y==-11.).all())
                else:
                    module['relax'][(1,)](x,y,len(x),8,count)
                    self.assertTrue((y==1+count).all())

    def test_invalid_roles_and_bodies(self):
        for old,new in [('STEPS:tl.constexpr','STEPS'),('static_range(STEPS)','static_range(n)'),
                        ('static_range(STEPS)','static_range(B)'),('static_range(STEPS)','static_range(STEPS+1)'),
                        ('static_range(STEPS)','static_range(0,STEPS,0)'),
                        ('static_range(STEPS)','static_range(STEPS,16)'),
                        ('r=r*0.5+v','r=r*STEPS+v'),('r=r*0.5+v','r=tl.load(x+i,mask=valid)'),
                        ('r=r*0.5+v','tl.store(y+i,r,mask=valid)'),('r=r*0.5+v','STEPS=r'),
                        ('r=r*0.5+v','r=tl.sum(v,axis=0)'),('r=r*0.5+v','break')]:
            with self.subTest(new=new):
                self.assertGreater(compile_fixture(TRITON.replace(old,new),reject=True),0)


class CountedFlags(unittest.TestCase):
    def test_flag_product(self):
        from validation.round96.fixtures import TRITON as flagged
        mod=compile_fixture(flagged)
        with session('cpu'):
            x=torch.arange(-4.,5.)
            y=torch.empty_like(x)
            for count in range(1,17):
                for neg in (False,True):
                    for decay in (True,False):
                        r=-x if neg else x
                        for i in range(count):
                            r=r*.5+x if decay else r*.25-x
                        mod['relax'][(1,)](x,y,len(x),16,count,DECAY=decay,NEG=neg)
                        torch.testing.assert_close(y,r,atol=0,rtol=0)

    def test_bad_combination_never_launches(self):
        from validation.round96.fixtures import TRITON as flagged
        mod=compile_fixture(flagged.replace('r=r*0.25-v','r=tl.unknown(v)'))
        def grid(meta):
            self.fail('unvalidated combination reached the grid')
        with session('cpu'):
            x=torch.ones(7)
            y=torch.full_like(x,-23.)
            for bad in (False,0,2,1.,None,torch.tensor(True)):
                with self.assertRaises(Unsupported):
                    mod['relax'][grid](x,y,7,8,4,True,bad)
                self.assertTrue((y==-23).all())
            mod['relax'][(1,)](x,y,7,8,1,True,True)
            self.assertTrue((y==.5).all())

    def test_no_flag_alias_or_runtime_guard(self):
        from validation.round96.fixtures import TRITON as flagged
        for old,new in [('if NEG:', 'if B:'),('if DECAY:','if STEPS:'),('if NEG:','if v:'),
                        ('NEG:tl.constexpr','NEG'),('if RESIDUAL:','if n:'),
                        ('if NEG:', 'if x.dtype.element_ty == tl.float16:')]:
            with self.subTest(new=new):
                self.assertGreater(compile_fixture(flagged.replace(old,new),reject=True),0)
