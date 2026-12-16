import importlib.util
import unittest

import numpy as np
import torch
from metalport import cupy_ops as cp
from metalport.cuda_binding import resolve
from metalport.cuda_subset import lower,metal
from metalport.runtime import Unsupported,session
from validation.round108.fixtures import DECL,GATE,HOST,SWISH

STEP='''if(gate<0.0f) gate=0.0f;
    if(gate>6.0f) { gate=6.0f; }'''
UPDATE='''if(gate<0.0f) gate*=-1.0f; else {gate+=1.0f;}
    const float saved=gate;
    if(gate>6.0f) gate-=6.0f;'''


@unittest.skipUnless(importlib.util.find_spec('pycparser'),'optional CUDA parser')
class LocalUpdates(unittest.TestCase):
    def test_version_order(self):
        for src in GATE,SWISH:
            plan=lower(src,'act')
            self.assertEqual(len(plan.locals),4)
            self.assertEqual(plan.locals[2][-1],('local',1))
            self.assertEqual(plan.locals[3][-1],('local',2))
            self.assertEqual(metal(plan).count('?'),2)
            self.assertTrue(callable(resolve(DECL,src+HOST,['activate'],{}).activate))

    def test_invalid_targets(self):
        for old,new in [('float gate','const float gate'),('float gate','volatile float gate'),
                        ('gate=x+3.0f','gate'),('gate=0.0f','x=0.0f'),('gate=0.0f','n=0.0f'),
                        ('gate=0.0f','src[i]=0.0f'),('gate=0.0f','gate=src[i+1]'),
                        ('gate=0.0f','gate=dst[i]'),('gate=0.0f','gate/=2.0f'),
                        ('gate=6.0f;', 'gate=6.0f; return;'),('gate=6.0f;', 'gate=6.0f; gate+=1.0f;'),
                        ('gate=6.0f;', '__syncthreads();'),('gate<0.0f','src[i-1]<0.0f'),
                        (STEP,'float r=x; if(gate>0.0f)gate=x; else r=x;')]:
            src=GATE.replace(old,new)
            self.assertNotEqual(src,GATE)
            with self.subTest(new=new):
                self.assertIsNone(lower(src,'act'))
                with self.assertRaises(Unsupported):
                    resolve(DECL,src+HOST,['activate'],{})

    def test_update_limit(self):
        for count in (6,7):
            src=GATE.replace(STEP,'if(gate<1.0f) gate+=0.5f;'*count)
            self.assertEqual(lower(src,'act') is not None,count==6)

    @unittest.skipUnless(torch.backends.mps.is_available(),'MPS')
    def test_compound_and_alias(self):
        src=GATE.replace(STEP,UPDATE).replace('gate*0.1666666716337204f','saved+gate')
        a=np.array([-12,-9,-6,-3,0,2,3,6,12],np.float32)
        b=np.where(a+3<0,-(a+3),a+4)
        ref=b+np.where(b>6,b-6,b)
        with session('mps'):
            x=cp.asarray(a.copy())
            out=cp.zeros(len(a),dtype=cp.float32)
            fn=cp.RawKernel(src,'act')
            fn((1,),(32,),(x,out,np.int32(len(a))))
            np.testing.assert_array_equal(out.get(),ref)
            for dst,n in ((x,len(a)),(out,len(a)+1),(out,len(a)-1)):
                with self.assertRaises(Unsupported):
                    fn((1,),(32,),(x,dst,np.int32(n)))
            np.testing.assert_array_equal(x.get(),a)
            np.testing.assert_array_equal(out.get(),ref)
