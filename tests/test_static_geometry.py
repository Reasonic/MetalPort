import ast
import unittest

import torch

from metalport.cuda_binding import resolve
from metalport.runtime import Unsupported,session
from metalport.vector import Kernel
from metalport.vector_plan import translate
from validation.round86.fixtures import TRITON,DECL,wrapper


class Geometry(unittest.TestCase):
    def test_binding(self):
        for key in ('cascade','pingpong'):
            for spec in ('constexpr int','int','const int'):
                src=wrapper(key).replace('constexpr int',spec)
                self.assertTrue(callable(resolve(DECL,src,'apply_tile',{}).apply_tile))

    def test_guards(self):
        for old,new in [('width=64','width=128'),('width=64','width=064'),('width=64','width=0'),
                        ('width-1','width+1'),('/width','/32'),('groups, width','length, width'),
                        ('groups, width','groups, 32'),('groups, width','groups, width, 8'),
                        ('int groups','int width'),('int length','int left'),('int width','int result'),
                        ('left.numel','right.numel'),('right.data_ptr','left.data_ptr'),
                        ('constexpr int width','constexpr int return'),('return result','return right'),
                        ('const int groups','width++; int groups'),('width=64','width=length')]:
            with self.subTest(change=new),self.assertRaises(Unsupported):
                resolve(DECL,wrapper('cascade').replace(old,new),'apply_tile',{})

    def test_static_guards(self):
        for predicate in ('v > 0','j % 0 == 1','j % n == 1','j < B','0 < j < 2',
                          'j == True','j == 0.0','j is 1','j & 1','j > 1048577'):
            with self.subTest(predicate=predicate),self.assertRaises(ValueError):
                translate(ast.parse(TRITON.replace('j % 2 == 0',predicate)).body[2])
        for source in (TRITON.replace('1,7','-1,7'),
                       TRITON.replace('j % 2 == 0','j > 10').replace('a=a*0.5+v','tl.store(y+i,a,mask=m)'),
                       TRITON.replace('a=a*0.5+v','j=a'),TRITON.replace('a=a*0.5+v','a=tl.load(x+i)')):
            with self.assertRaises(ValueError):
                translate(ast.parse(source).body[2])

    @unittest.skipUnless(torch.backends.mps.is_available(),'MPS required')
    def test_offset_lane(self):
        with session('mps'):
            for value in (.25,.00390625,.125,.1):
                spec=translate(ast.parse(TRITON.replace('0.25',str(value))).body[2])
                fn=Kernel(((spec,None),))
                x=torch.arange(39,device='mps').float()[1:]
                y=torch.full((46,),-55.,device='mps')
                fn[(3,)](x,y[3:41],38,16)
                ref=x
                for _ in range(3):
                    ref=(ref-x*value)*.5+x
                torch.testing.assert_close(y[3:41],ref,atol=0,rtol=0)
                self.assertTrue((y[:3]==-55).all() and (y[41:]==-55).all())
                with self.assertRaises(Unsupported):
                    fn[(3,)](x,x,38,16)
