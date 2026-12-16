"""xFormers segmented attention and 5D grouped layouts."""
from pathlib import Path
import tempfile
import unittest

import torch
from metalport.compat import run_script, prepare
from metalport.runtime import Unsupported, session
from metalport.xops import (BlockDiagonalMask, BlockDiagonalCausalWithOffsetPaddedKeysMask,
                             memory_efficient_attention as attend)


def reference(q,k,v,align=None,window=None):
    q,k,v = [t.cpu().double().transpose(1,2) for t in (q,k,v)]
    a = q @ k.transpose(-1,-2) / (q.shape[-1]**.5)
    if align:
        shift = k.shape[2]-q.shape[2] if align=='right' else 0
        visible = torch.ones_like(a,dtype=torch.bool).tril(shift)
        if window:
            visible = visible.triu(shift-window+1)
        a = a.masked_fill(~visible, -torch.inf)
    return (a.softmax(-1) @ v).transpose(1,2).float()


class BlockMasks(unittest.TestCase):
    def check(self, device):
        rng = torch.Generator().manual_seed(333)
        def t(*shape):
            return torch.randn(*shape,generator=rng).to(device)
        with session(device):
            qs = [t(2,3,2,8), t(1,5,2,8)]
            ks = [t(2,7,2,8), t(1,6,2,8)]
            vs = [t(2,7,2,4), t(1,6,2,4)]
            mask,q,k,v = BlockDiagonalMask.from_tensor_lists_qkv(qs,ks,vs)
            for bias,align,window in [(mask,None,None),(mask.make_causal(),'left',None),
                                     (mask.make_local_attention(2),'left',2),
                                     (mask.make_causal_from_bottomright(),'right',None),
                                     (mask.make_local_attention_from_bottomright(3),'right',3)]:
                parts = bias.split_queries(attend(q,k,v,bias))
                for out,x,y,z in zip(parts,qs,ks,vs,strict=True):
                    self.assertEqual(out.device.type,device)
                    torch.testing.assert_close(out.cpu(),reference(x,y,z,align,window),rtol=2e-5,atol=2e-5)
                for part,ref in zip(bias.split_kv(k),ks,strict=True):
                    torch.testing.assert_close(part,ref)
            # Large values in padding must never enter attention.
            pad = BlockDiagonalCausalWithOffsetPaddedKeysMask.from_seqlens([2,2],5,[3,4])
            q,k,v = t(1,4,2,8), t(1,10,2,8), t(1,10,2,8)
            v[:,3:5] = 10000
            v[:,9] = -10000
            actual = attend(q,k,v,pad)
            expected = torch.cat([reference(q[:,:2],k[:,:3],v[:,:3],'right'),
                                  reference(q[:,2:],k[:,5:9],v[:,5:9],'right')],1)
            torch.testing.assert_close(actual.cpu(),expected,atol=2e-5,rtol=2e-5)
            for bs in [1,2]:
                q = t(bs,3,2,4,8)
                k,v = [t(bs,5,2,1,8).expand(-1,-1,-1,4,-1) for _ in range(2)]
                expected = reference(*(x.flatten(2,3) for x in (q,k,v)))
                torch.testing.assert_close(attend(q,k,v).cpu().flatten(2,3),expected,atol=2e-5,rtol=2e-5)
                bias = t(bs,2,4,3,5)
                want = torch.stack([attend(q[:,:,i],k[:,:,i],v[:,:,i],bias[:,i]) for i in range(2)],dim=2)
                torch.testing.assert_close(attend(q,k,v,bias),want,atol=2e-5,rtol=2e-5)

    def test_cpu(self):
        self.check('cpu')

    @unittest.skipUnless(torch.backends.mps.is_available(),'requires MPS')
    def test_mps(self):
        self.check('mps')

    def test_rejections(self):
        with self.assertRaises(Unsupported):
            BlockDiagonalMask.from_seqlens([3,4],[2,4]).make_causal_from_bottomright()
        with self.assertRaises(Unsupported):
            BlockDiagonalCausalWithOffsetPaddedKeysMask.from_seqlens([1],2,[3])
        with session('cpu'):
            x = torch.ones(1,4,2,4)
            with self.assertRaises(Unsupported):
                attend(x,x,x,BlockDiagonalMask.from_seqlens([3]))
            with self.assertRaises(Unsupported):
                attend(x,x,x,BlockDiagonalMask.from_seqlens([4]).make_local_attention(0))

    def test_public_imports(self):
        with tempfile.TemporaryDirectory() as folder:
            entry = Path(folder)/'infer.py'
            entry.write_text("""import torch
from xformers.ops import fmha
from xformers.ops.fmha.attn_bias import BlockDiagonalMask
a = torch.ones(1,3,2,4).cuda()
bias,x = BlockDiagonalMask.from_tensor_list([a,2*a])
y = fmha.memory_efficient_attention(x,x,x,attn_bias=bias)
torch.testing.assert_close(bias.split(y)[1],2*a)
""")
            self.assertEqual(prepare(entry)['review_count'],0)
            for mode in ['dynamic','source']:
                self.assertEqual(run_script(entry,[],'cpu',placement=mode)['calls']['memory_efficient_attention/blocks'],1)
