import importlib.util
import unittest
from unittest.mock import patch

import torch

from metalport.hf_attention import register, _attention
from metalport.runtime import session, Unsupported


@unittest.skipUnless(importlib.util.find_spec('transformers'), 'optional Transformers')
class GroupedBackend(unittest.TestCase):
    def setUp(self):
        try:
            from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS
            from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
        except ImportError:
            self.skipTest('requires the Transformers attention and mask registries')
        self.masks=ALL_MASK_ATTENTION_FUNCTIONS
        self.functions=ALL_ATTENTION_FUNCTIONS

    def test_separate_registration(self):
        original=self.functions['sdpa']
        name=register()
        self.assertEqual(register(),name)
        self.assertIs(self.functions[name],_attention)
        self.assertIs(self.masks[name],self.masks['sdpa'])
        self.assertIs(self.functions['sdpa'],original)
        self.functions[name]=original
        try:
            with self.assertRaises(Unsupported):
                register()
        finally:
            del self.functions[name]

    @unittest.skipUnless(torch.backends.mps.is_available(),'MPS')
    def test_delegation(self):
        q=torch.ones(1,4,2,64,dtype=torch.float16,device='mps')
        k=torch.ones(1,2,1024,64,dtype=q.dtype,device=q.device)
        mask=torch.ones((2,1024),dtype=torch.bool,device=q.device)
        mod=torch.nn.Identity().eval()
        mod.num_key_value_groups=2
        with patch('transformers.integrations.sdpa_attention.sdpa_attention_forward') as sdpa:
            _attention(mod,q,k,k,mask)
            with torch.inference_mode():
                for options in ({'is_causal':True},{'dropout':0.1},{'sliding_window':256},{'softcap':3.}):
                    _attention(mod,q,k,k,mask,**options)
                _attention(mod,q,k,k,mask.int())
                _attention(mod.train(),q,k,k,mask)
            self.assertEqual(sdpa.call_count,7)

    @unittest.skipUnless(torch.backends.mps.is_available(),'MPS')
    @torch.inference_mode()
    def test_llama_cache(self):
        from transformers import LlamaConfig,LlamaForCausalLM
        config=LlamaConfig(hidden_size=128,num_attention_heads=4,num_key_value_heads=2,
                           num_hidden_layers=2,intermediate_size=256,vocab_size=64)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(118)
            model=LlamaForCausalLM(config).eval().half().to('mps')
        model.set_attn_implementation(register())
        x=(torch.arange(1028,device='mps')%64).view(1,-1)
        with session('mps') as counts:
            prefix=model(input_ids=x[:,:1024],use_cache=True).past_key_values
            current=model(input_ids=x[:,1024:],past_key_values=prefix,use_cache=True).logits
            self.assertEqual(counts['attention/transformers_grouped'],2)
        model.set_attn_implementation('sdpa')
        ref=model(input_ids=x,use_cache=False).logits[:,-4:]
        self.assertLess(float((current.float()-ref.float()).norm()/ref.float().norm()),.003)
