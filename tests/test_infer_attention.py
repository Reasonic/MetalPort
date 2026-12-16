import unittest
import torch
from metalport.infer_attention import single_prefill_with_kv_cache as prefill
from metalport.infer_attention import single_decode_with_kv_cache as decode
from metalport.runtime import Unsupported


class SingleRequestTests(unittest.TestCase):
    @torch.inference_mode()
    def test_mask_replaces_causal_and_preserves_cache(self):
        q=torch.zeros(3,4,8)
        k=torch.ones(5,2,8)
        v=torch.arange(30.).reshape(5,2,3)
        mask=torch.zeros(3,5,dtype=torch.bool)
        mask[0,4]=mask[2,0]=mask[2,3]=True
        saved=[x.clone() for x in (q,k,v,mask)]
        result=prefill(q,k,v,causal=True,custom_mask=mask,window_left=1)
        expected=torch.stack([v[4],torch.zeros_like(v[0]),v[3]]).repeat_interleave(2,1)
        torch.testing.assert_close(result,expected)
        for x,y in zip(saved,(q,k,v,mask)):
            torch.testing.assert_close(x,y)

    @torch.inference_mode()
    def test_decode_is_last_prefill(self):
        gen=torch.Generator().manual_seed(760)
        q,k,v=[torch.randn(shape,generator=gen) for shape in [(4,4,16),(9,2,16),(9,2,16)]]
        for encoding in ('NONE','ROPE_LLAMA'):
            opts=dict(pos_encoding_mode=encoding,window_left=3,logits_soft_cap=2.3)
            a=prefill(q,k,v,causal=True,**opts)
            b=decode(q[-1],k.transpose(0,1),v.transpose(0,1),kv_layout='HND',**opts)
            torch.testing.assert_close(a[-1],b)
        torch.testing.assert_close(decode(q[0],k,v,window_left=0),v[-1].repeat_interleave(2,0))

    @torch.inference_mode()
    def test_reject(self):
        x=torch.zeros(3,2,8)
        for opts in (dict(custom_mask=x),dict(custom_mask=x[:,:,0].bool()),dict(kv_layout='NH'),
                     dict(pos_encoding_mode='ALIBI',logits_soft_cap=1e-50),dict(pos_encoding_mode='INVALID'),dict(rope_scale=0),dict(return_lse=1),
                     dict(packed_custom_mask=x),dict(use_fp16_qk_reduction=True),dict(scale_q=1.),
                     dict(backend='fa3'),dict(window_left=-2),dict(logits_soft_cap=-1.),
                     dict(sm_scale=float('nan')),dict(causal=1),dict(o_dtype=torch.float16)):
            with self.assertRaises(Unsupported):
                prefill(x,x,x,**opts)
        for bad in (x[:,:1],x.half(),x[0],x[:,:,:7],x[:0]):
            with self.assertRaises(Unsupported):
                prefill(bad,x,x)
        for opts in (dict(use_tensor_cores=True),dict(k_scale=1.),dict(return_lse=1)):
            with self.assertRaises(Unsupported):
                decode(x[0],x,x,**opts)
        with self.assertRaises(Unsupported):
            prefill(x,x[:1],x[:1],causal=True)
        with self.assertRaises(Unsupported):
            prefill(x[:,:,:7],x[:,:,:7],x,pos_encoding_mode='ROPE_LLAMA')

    @torch.inference_mode()
    def test_independent_context_length(self):
        q=torch.randn(11,6,8)
        k=torch.randn(3,2,8)
        for width in (8,5):
            v=torch.randn(3,2,width)
            a=prefill(q,k,v)
            scores=torch.einsum('thd,shd->hts',q,k.repeat_interleave(3,1))/8**.5
            b=torch.einsum('hts,shd->thd',scores.softmax(-1),v.repeat_interleave(3,1))
            torch.testing.assert_close(a,b)
            torch.testing.assert_close(prefill(q,k,v,custom_mask=torch.ones(11,3,dtype=torch.bool)),b)
            for opts in (dict(window_left=2),dict(pos_encoding_mode='ROPE_LLAMA'),dict(causal=True)):
                with self.assertRaises(Unsupported):
                    prefill(q,k,v,**opts)

    def test_no_implicit_gradients(self):
        x=torch.ones(3,2,8,requires_grad=True)
        with self.assertRaises(Unsupported):
            prefill(x,x,x)
