import unittest

import torch
import metalport
from metalport.infer_paged import BatchPrefillWithPagedKVCacheWrapper
from metalport.runtime import Unsupported


@unittest.skipUnless(torch.backends.mps.is_available(),'MPS')
class PagedPrecision(unittest.TestCase):
    def setUp(self):
        ctx=metalport.enable('mps')
        self.addCleanup(ctx.close)
        self.op=BatchPrefillWithPagedKVCacheWrapper(torch.empty(64,device='mps'))
        self.meta=[torch.tensor(v,dtype=torch.int32,device='cpu') for v in ([0,1],[0,1],[0],[2])]
        self.q=torch.ones((1,2,64),device='mps',dtype=torch.bfloat16)
        self.k=torch.zeros((1,2,1,64),device='cpu',dtype=torch.bfloat16)
        self.v=torch.zeros_like(self.k)
        self.v[0,1]=1

    def check(self,**options):
        self.op.plan(*self.meta,2,1,64,2,q_data_type=torch.bfloat16,sm_scale=1.,**options)
        result,lse=self.op.run_return_lse(self.q,(self.k.to('mps'),self.v.to('mps')))
        scores=self.k.double().sum(-1).flatten()
        if 'logits_soft_cap' in options:
            cap=options['logits_soft_cap']
            scores=cap*(scores/cap).tanh()
        ref=scores.softmax(-1)[1].bfloat16()
        self.assertTrue(torch.equal(result.cpu(),ref.expand(result.shape)))
        expected=(scores.logsumexp(0)/torch.tensor(2.,dtype=torch.float64,device='cpu').log()).float()
        torch.testing.assert_close(lse.cpu(),expected.expand(lse.shape),atol=2e-6,rtol=2e-7)

    def test_cancellation(self):
        self.k[0,1,0,0]=2**30
        self.k[0,1,0,32]=1
        self.k[0,1,0,1]=-2**30
        self.check()
        self.check(logits_soft_cap=2.)

    def test_center_residual(self):
        for sign in (-1,1):
            self.k[:,:,:,0]=sign*2**34
            self.k[0,0,0,1]=sign*256
            self.k[0,1,0,1]=sign*258
            self.check(custom_mask=torch.ones(2,dtype=torch.bool,device='mps'))
            self.check(packed_custom_mask=torch.tensor([3],dtype=torch.uint8,device='cpu'))

    def test_wrong_precision_rejected(self):
        self.op.plan(*self.meta,2,1,64,2,q_data_type=torch.bfloat16)
        with self.assertRaises(Unsupported):
            self.op.run(self.q,(self.k.to('mps').half(),self.v.to('mps')))
