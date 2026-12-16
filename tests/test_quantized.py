import unittest
import torch
import json
from metalport.quantized import Int8Linear, load_linear
from metalport.runtime import session, Unsupported


class Quantized(unittest.TestCase):
    def check(self,device):
        with session(device) as counts:
            for kind in ('fp4','nf4'):
                metadata=dict(shape=[9,10],quant_type=kind,blocksize=64,dtype='float32')
                key='l.weight.quant_state.bitsandbytes__'+kind
                state={key:torch.tensor(list(json.dumps(metadata).encode()),dtype=torch.uint8),
                       'l.weight':torch.arange(45,dtype=torch.uint8)[:,None],
                       'l.weight.absmax':torch.tensor([2.,3.]),
                       'l.weight.quant_map':torch.arange(16,dtype=torch.float32)/16}
                layer=load_linear(state,'l',device=device)
                ref=torch.tensor([n for i in range(45) for n in divmod(i,16)])/16
                ref[:64]*=2
                ref[64:]*=3
                torch.testing.assert_close(layer.weight.cpu(),ref.view(9,10),atol=0,rtol=0)
                for k,v in ((key,torch.tensor([255],dtype=torch.uint8)),
                            ('l.weight',state['l.weight'][:7]),('l.weight.absmax',torch.tensor([2.,-3.])),
                            ('l.weight.quant_map',torch.full((16,),float('nan')))):
                    with self.assertRaises(Unsupported):
                        load_linear({**state,k:v},'l',device=device)
            gen=torch.Generator().manual_seed(4)
            x=torch.randn(7,1541,generator=gen)
            x[0].zero_()
            x[1,15]=6.
            x[3,1536]=-8.
            w=torch.randint(-127,128,(17,1541),generator=gen,dtype=torch.int8)
            stats=torch.rand(17,generator=gen)
            bias=torch.randn(17,generator=gen)
            for limit in (0.,6.):
                mask=x.abs()>=limit if limit else torch.zeros_like(x,dtype=torch.bool)
                cols=mask.any(0)
                a=x.masked_fill(mask,0.)
                scales=a.abs().amax(1,keepdim=True)
                q=(a*(127./scales)).nan_to_num().round().int()
                q[:,cols]=0
                ref=(q@w.int().T).float()*(scales*stats)/(127*127)+bias
                ref+=x[:,cols]@(w[:,cols].float().T*stats/127)
                y=Int8Linear(w.to(device),stats.to(device),bias.to(device),limit)(x.to(device))
                torch.testing.assert_close(y.cpu(),ref,atol=2e-5,rtol=1e-5)
            self.assertEqual(counts['bnb/outliers'],1)

    def test_cpu(self):
        self.check('cpu')

    @unittest.skipUnless(torch.backends.mps.is_available(),'MPS required')
    def test_mps(self):
        self.check('mps')
