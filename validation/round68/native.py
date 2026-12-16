"""Independent PyTorch MPS control for the single-position R1 MoE."""
import json
import os
from statistics import median

import torch
import torch.nn.functional as F
import r1
from data import decode
from measure import OUT,moe_reference,timed


@torch.inference_mode()
def main():
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    torch.set_num_threads(4)
    x,gate,read=r1.prepare()
    ref=moe_reference(x,gate,read)
    selected=sorted(ref['ids'][0].tolist())
    gpu=x.to('mps')
    def load():
        router={k:v.float().to('mps') for k,v in gate.items()}
        experts={i:{k:v.to('mps') for k,v in decode(read(i)).items()} for i in [-1]+selected}
        return router,experts
    (router,experts),setup=timed(load)
    def expert(i,z):
        w=experts[i]
        return F.linear(F.silu(F.linear(z,w['w1.weight']))*F.linear(z,w['w3.weight']),w['w2.weight'])
    def step():
        scores=F.linear(gpu,router['weight']).sigmoid()
        ranked=(scores+router['bias']).view(1,8,32)
        groups=ranked.topk(2,dim=2).values.sum(-1).topk(4).indices
        mask=torch.ones_like(ranked[:,:,0],dtype=torch.bool).scatter_(1,groups,False)
        ids=ranked.masked_fill(mask.unsqueeze(-1),-torch.inf).flatten(1).topk(8).indices
        coeff=scores.gather(1,ids)
        coeff=coeff/coeff.sum(-1,keepdim=True)*2.5
        y=torch.zeros_like(gpu)
        counts=torch.bincount(ids.flatten(),minlength=256).tolist()
        for i,n in enumerate(counts):
            if n:
                rows,slots=torch.where(ids==i)
                y[rows]+=expert(i,gpu[rows])*coeff[rows,slots,None]
        return y+expert(-1,gpu),ids
    times=[]
    for _ in range(10):
        (out,ids),elapsed=timed(step)
        times.append(elapsed)
        assert out.device.type=='mps' and torch.equal(ids.cpu(),ref['ids'])
        delta=((out.cpu()-ref['output']).norm()/ref['output'].norm()).item()
        assert delta<1e-4
    result=dict(setup_ms=setup,cold_ms=times[0],repeat_ms=times[1:],median_ms=median(times[1:]),
                ids=ids.tolist(),output_l2=delta,device='mps',fallback='0')
    print('native',result['median_ms'],delta)
    (OUT/'native.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
