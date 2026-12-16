"""Paired optimization with a weight-only reload and independent CPU controls."""
from io import BytesIO
import json
from pathlib import Path
import os
import sys
from statistics import median
from time import perf_counter
import torch
import torch.nn.functional as F
from metalport import training

HERE=Path(__file__).resolve().parent
OUT=HERE.parents[1]/'outputs/round40'


def run(device,mixed):
    mps=device=='mps'
    g=torch.Generator().manual_seed(108)
    def rand(*shape):
        return torch.randn(*shape,generator=g)
    x=rand(2,8,12,11)
    grid=torch.rand(2,8,7,2,generator=g)*2.3-1.15
    y=F.linear(F.grid_sample(x,grid,padding_mode='border',align_corners=True).permute(0,2,3,1),
               rand(3,8)*.25,rand(3)*.1)
    initial=[rand(3,8)*.05,torch.zeros(3)]
    if mps:
        from backend import forward,transfer
        sync=torch.mps.synchronize
    else:
        sync=lambda:None
        transfer=lambda t:t.clone()
        def forward(x,grid,w,b,mixed):
            z=F.grid_sample(x,grid,padding_mode='border',align_corners=True)
            with torch.autocast('cpu',dtype=torch.bfloat16,enabled=mixed):
                return F.linear(z.permute(0,2,3,1),w,b)
    x,grid,y=map(transfer,(x,grid,y))
    x.requires_grad_()
    grid.requires_grad_()

    def fresh():
        params=[torch.nn.Parameter(transfer(t)) for t in initial]
        return params,torch.optim.AdamW(params,lr=.05,foreach=False)

    def state():
        return [v.detach().cpu().clone() for p in params for v in
                (p,opt.state[p]['exp_avg'],opt.state[p]['exp_avg_sq'],opt.state[p]['step'])]

    def step():
        opt.zero_grad(set_to_none=True)
        grid.grad=x.grad=None
        sync()
        t=perf_counter()
        out=forward(x,grid,*params,mixed)
        assert out.dtype==(torch.bfloat16 if mixed else torch.float32)
        loss=F.mse_loss(out.float(),y)
        loss.backward()
        opt.step()
        sync()
        ms=(perf_counter()-t)*1000
        for p in params:
            assert opt.state[p]['exp_avg'].device.type==opt.state[p]['exp_avg_sq'].device.type==device
        assert out.device.type==device and all(v.grad.device.type==device for v in [x,grid,*params])
        return loss.item(),ms

    params,opt=fresh()
    losses,times=[],[]
    buf=BytesIO()
    for i in range(64):
        loss,ms=step()
        losses.append(loss)
        times.append(ms)
        if i==0:
            grads=[t.grad.detach().cpu().clone() for t in [x,grid,*params]]
        if i==31:
            torch.save((params,opt.state_dict()),buf)
    final=state()
    buf.seek(0)
    saved,moments=torch.load(buf,map_location='cpu',weights_only=True)
    params,opt=fresh()
    for new,old in zip(params,saved):
        with torch.no_grad():
            new.copy_(old)
    opt.load_state_dict(moments)
    again=[step()[0] for _ in range(32)]
    resumed=state()
    for a,b in zip(final,resumed):
        torch.testing.assert_close(a,b,atol=0,rtol=0)
    assert losses[32:]==again and losses[-1]<losses[0]*.01
    return grads,final,dict(losses=losses,ms=times,median_ms=median(times[4:]),resume_exact=True)


def main(mode):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    results=dict(mode=mode,device='mps',fallback='0')
    controls=[run('cpu',flag) for flag in (False,True)]
    with training.enable('mps',root=HERE,placement=mode) as active:
        for flag,key in [(False,'fp32'),(True,'bf16')]:
            refs,baseline,cpu=controls[flag]
            grads,final,r=run('mps',flag)
            for which,a,b in [('gradients',grads,refs),('state',final,baseline)]:
                r[which]=[(v-w).abs().max().item() for v,w in zip(a,b)]
            print(mode,key,max(r['gradients']),max(r['state']),r['losses'][-1],r['median_ms'])
            assert max(r['gradients'])<(.005 if flag else 1e-5)
            assert max(r['state'])<(.015 if flag else 1e-4)
            results[key]=dict(mps=r,cpu=cpu)
        results['calls']=dict(active.counts)
        print(active.counts)
        assert active.counts['training/grid_adjoint_metal']==192
    (OUT/(mode+'.json')).write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main(sys.argv[1])
