"""Pretrained nanoGPT generation using serialized projections and independent quantized controls."""
import hashlib
import json
import os
from statistics import median
import sys
from time import perf_counter
from pathlib import Path
import torch
from torch import nn
from safetensors.torch import load_file
import metalport
from metalport.quantized import load_linear
from pack import checkpoint,NANO,LOCK
from reference import B,PIN,reference,ROOT

HERE=Path(__file__).resolve().parent
OUT=ROOT/'outputs/round34'


class Control(nn.Module):
    def __init__(self,w,scale,quant):
        super().__init__()
        self.w=w
        self.scale=scale
        self.quant=quant

    def forward(self,x):
        a=x.reshape(-1,x.size(-1))
        q,s,cols=self.quant(a.clone(),threshold=3.)
        dot=(q.int()@self.w.int().T).float()
        y=dot*(s[:,None]*self.scale[None,:])*6.200124e-05
        if cols.numel():
            y=y+a[:,cols]@(self.w[:,cols].float().T*self.scale/127.)
        return y.view(*x.shape[:-1],-1)


def controls(ref,state,name,fmt):
    k=name+'.weight'
    if fmt=='int8':
        return Control(state[k],state[name+'.SCB'],ref['int8_vectorwise_quant'])
    meta=json.loads(bytes(state[k+'.quant_state.bitsandbytes__'+fmt].tolist()))
    scale=state[k+'.absmax']
    if fmt=='nf4':
        scale=ref['dequantize_blockwise'](scale,state[k+'.nested_absmax'],state[k+'.nested_quant_map'],
                                          256,torch.float32)+meta['nested_offset']
    # Use the serialized lookup table. The default CPU FP4 table rounds
    # several entries compared with the canonical checkpoint encoding.
    ref['CODE'][fmt]=state[k+'.quant_map']
    w=ref['dequantize_4bit'](state[k],scale,64,fmt,meta['shape'],torch.float32)
    layer=nn.Linear(w.size(1),w.size(0),bias=False,device='meta')
    layer.weight=nn.Parameter(w,requires_grad=False)
    return layer


def run(mode):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    device='cpu' if mode=='cpu' else 'mps'
    sync=torch.mps.synchronize if device=='mps' else lambda:None
    saved=checkpoint()
    ref=reference()
    sys.path.insert(0,str(NANO))
    from model import GPT,GPTConfig
    assert Path(sys.modules['model'].__file__).resolve()==NANO/'model.py'
    report=dict(mode=mode,device=device,lock=LOCK,reference=PIN,fallback='0',cases={})
    tensors={}
    with metalport.enable(device,root=HERE,placement='source' if mode=='cpu' else mode) as active:
        import backend
        for fmt in ('fp32','nf4','fp4','int8'):
            net=GPT(GPTConfig(**saved['model_args']))
            net.load_state_dict(saved['model'],strict=True)
            net=backend.place(net.eval())
            entry={}
            if fmt!='fp32':
                path=B/(fmt+'.safetensors')
                entry['file_bytes']=path.stat().st_size
                entry['file_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
                bank=load_file(path)
                start=perf_counter()
                names=[k[:-7] for k in bank if k.endswith('.weight')]
                assert len(names)==24
                for name in names:
                    if device=='cpu':
                        layer=controls(ref,bank,name,fmt)
                    else:
                        layer=load_linear(bank,name,device=device,threshold=3.)
                    net.set_submodule(name,layer)
                sync()
                entry['install_ms']=(perf_counter()-start)*1000
                if device=='mps':
                    if fmt=='int8':
                        k=names[0]
                        w=backend.int8_vectorwise_dequant(net.get_submodule(k).weight,net.get_submodule(k).SCB)
                        torch.testing.assert_close(w.cpu(),bank[k+'.weight'].float()*bank[k+'.SCB'][:,None]/127.)
                    else:
                        for name in names:
                            k=name+'.weight'
                            q=backend.QuantState.from_dict({s:t for s,t in bank.items() if s.startswith(k+'.')},device)
                            w=backend.dequantize_4bit(backend.place(bank[k]),q)
                            assert torch.equal(w,net.get_submodule(name).weight)
                            expected=controls(ref,bank,name,fmt).weight
                            torch.testing.assert_close(w.cpu(),expected,atol=1e-7,rtol=1e-6)
            assert all(p.device.type==device for p in net.parameters())
            hits=[]
            def verify(layer,args,out):
                assert args[0].device.type==out.device.type==device
                hits.append(1)
            handles=[layer.register_forward_hook(verify) for name,layer in net.named_modules()
                     if name.endswith(('c_attn','c_fc','c_proj'))]
            starts=[torch.tensor([s],device=device) for s in ([21,19,24,17],[0,14,5,1,28,3,8,9,7,12])]
            def generate(x):
                logits=[]
                for _ in range(12):
                    y=net(x)[0][:,-1]
                    logits.append(y)
                    x=torch.cat((x,y.argmax(-1,keepdim=True)),1)
                return torch.cat(logits)
            result=torch.stack([generate(x) for x in starts])
            assert len(hits)==24*24
            for h in handles:
                h.remove()
            assert result.isfinite().all()
            entry.update(projection_calls=len(hits),tokens=result.argmax(-1).tolist())
            tensors[fmt]=result.cpu()
            times=[]
            teacher=starts[1]
            for j in range(6):
                sync()
                start=perf_counter()
                y=net(teacher)[0]
                sync()
                if j:
                    times.append(1000*(perf_counter()-start))
                torch.testing.assert_close(y[0,0],result[1,0])
            entry.update(ms=times,median_ms=median(times))
            report['cases'][fmt]=entry
            print(mode,fmt,entry['median_ms'],entry['tokens'][0],flush=True)
        report['calls']=dict(active.counts)
    torch.save(tensors,OUT/(mode+'.pt'))
    (OUT/(mode+'.json')).write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    run(sys.argv[1])
