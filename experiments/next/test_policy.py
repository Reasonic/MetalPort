import unittest
from dataclasses import replace
import numpy as np
from .policy import Trial,Signature,execute

class TestDispatch(unittest.TestCase):
    def setUp(self):
        x=np.ones((4,4),dtype='f')
        self.key=Signature.capture('dev',('v1',),'op',('dense',),(x,))
        self.transposed=Signature.capture('dev',('v1',),'op',('dense',),(x.T,))
        self.ok=Trial(self.key,(10,11,10),(8,7,9),True,True,2,True)
    def runop(self,mode,trial,key=None,fn=lambda:42,**opts):
        return execute(mode,self.key if key is None else key,lambda:0,fn,trial,np.isfinite,**opts)[0]
    def test_select(self):
        self.assertEqual(self.runop('strict',self.ok,fn=lambda:self.fail()),0)
        self.assertEqual(self.runop('optimized',self.ok),42)
        for k in [self.transposed,replace(self.key,device='other'),replace(self.key,software=('v2',)),
                  replace(self.key,contract=('causal',))]:
            self.assertEqual(self.runop('optimized',self.ok,k),0)
    def test_reject(self):
        for change in (dict(exact=False),dict(held_out_passed=False),dict(memory_passed=False),
                       dict(independent_models=1),dict(candidate_ms=(8,12,11)),dict(candidate_ms=(2,float('nan'),1))):
            self.assertEqual(self.runop('optimized',replace(self.ok,**change)),0)
        self.assertEqual(self.runop('optimized',self.ok,fn=lambda:float('nan')),0)
        def bad():raise RuntimeError('unsupported')
        self.assertEqual(self.runop('optimized',self.ok,fn=bad),0)
    def test_approximation(self):
        tr=replace(self.ok,approximate=True)
        self.assertEqual(self.runop('experimental',tr),0)
        self.assertEqual(self.runop('optimized',tr,allow_approximation=True),0)
        self.assertEqual(self.runop('experimental',tr,allow_approximation=True),42)
        self.assertEqual(self.runop('experimental',tr,self.transposed,allow_approximation=True),0)
