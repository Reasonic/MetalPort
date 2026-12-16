import importlib.util
import unittest

import numpy as np
import torch
from metalport import cupy_ops as cp
from metalport.cuda_binding import resolve
from metalport.cuda_subset import lower,metal
from metalport.runtime import Unsupported,session
from validation.round90.fixtures import SOURCES,DECL,wrapper


@unittest.skipUnless(importlib.util.find_spec('pycparser'),'optional CUDA parser')
class Branches(unittest.TestCase):
    def test_selects_and_depth(self):
        for name,code in SOURCES.items():
            plan=lower(code,name)
            self.assertEqual(metal(plan).count('?'),2)
            self.assertTrue(callable(resolve(DECL,wrapper(name),['blend'],{}).blend))
        prefix='if(a[i]>0.0f) y[i]=a[i]; else '
        for depth in (4,5):
            src=SOURCES['plane'].replace('if(v<0.0f) y[i]=v*0.125f;\n        else ',prefix*depth)
            self.assertEqual(lower(src,'plane') is not None,depth==4)

    def test_invalid_destinations(self):
        for old,new in [('y[i]=a[i]','y[i+1]=a[i]'),('y[i]=a[i]','y[i]+=a[i]'),
                        ('y[i]=a[i]','a[i]=0.0f'),('y[i]=a[i]','return'),
                        ('y[i]=a[i]','__syncthreads()'),('y[i]=a[i]','y[i]=b[i]; y[i]=a[i]'),
                        ('y[i]=a[i]','y[i]=y[i]'),('y[i]=a[i]','y[i]=b[i+1]'),
                        ('delta>0.5f','a[i-1]>0.5f'),('delta>0.5f','i>0'),
                        ('delta>0.5f','delta==0.5f'),('else{\n        y[i]=a[i];\n    }','')]:
            self.assertIn(old,SOURCES['residual'])
            with self.subTest(new=new):
                self.assertIsNone(lower(SOURCES['residual'].replace(old,new),'residual'))
                with self.assertRaises(Unsupported):
                    resolve(DECL,wrapper('residual').replace(old,new),['blend'],{})

    def test_partial_local_and_layout(self):
        for name,old,new in [('shrink','float r;','const float r;'),('shrink','else r=0.0f;',''),
                             ('shrink','else r=0.0f;','else r=r;'),('shrink','else r=0.0f;','else i=0;'),
                             ('shrink','r=a[i]-','r+=a[i]-'),('shrink','a[i]>=','r>='),
                             ('plane','else y[i]','else y[x*h+row]'),('plane','else y[i]','else y[x]'),
                             ('plane','else {v=b[i];}','else {v=b[x*h+row];}')]:
            self.assertIn(old,SOURCES[name])
            with self.subTest(new=new):
                self.assertIsNone(lower(SOURCES[name].replace(old,new),name))

    @unittest.skipUnless(torch.backends.mps.is_available(),'MPS required')
    def test_boundary_and_rejected_launch(self):
        host=np.array([-.75,-.5,-.25,0,.25,.5,.75],np.float32)
        with session('mps'):
            x=cp.asarray(host.copy())
            b=cp.zeros(7,dtype=cp.float32)
            y=cp.zeros(7,dtype=cp.float32)
            for name,ref in [('residual',np.clip(host,-.5,.5)),
                             ('shrink',np.sign(host)*np.maximum(np.abs(host)-.25,0))]:
                fn=cp.RawKernel(SOURCES[name],name)
                fn((1,),(32,),(x,b,y,np.int32(7)))
                np.testing.assert_array_equal(y.get(),ref)
                for dest,n in ((x,7),(y,8),(y,6)):
                    with self.assertRaises(Unsupported):
                        fn((1,),(32,),(x,b,dest,np.int32(n)))
                np.testing.assert_array_equal(y.get(),ref)
                np.testing.assert_array_equal(x.get(),host)
