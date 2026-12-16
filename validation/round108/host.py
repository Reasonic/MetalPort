"""CPU differential test of fixed fixture bodies. No GPU or runtime fallback."""
import ctypes
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
from unittest.mock import patch
import numpy as np
import torch
import torchvision
from PIL import Image
from metalport.cuda_subset import lower,metal
from measure import BASE,ROOT,OUT,inputs,SWISH,GATE
from validation.round98.score import runtime

PRELUDE="""using uint=unsigned int;
struct Index {int x;};
static Index blockDim{128},threadIdx{0},blockIdx{0};
"""


def compile_fixture(src,folder):
    # Only the two checked-in test fixtures are compiled here.
    assert src in (SWISH,GATE)
    body=metal(lower(src,'act')).split(' {\n',1)[1]
    original=src.replace('extern "C" __global__ ','')
    code=PRELUDE+original+"""
void emitted(const float *a0,float *a1,int a2,uint i){
"""+body+"""
extern "C" void run(const float *input,float *output,int n,int reference){
    for(int i=0;i<(n+127)/128*128;i++){
        if(reference){
            blockIdx.x=i/128;
            threadIdx.x=i%128;
            act(input,output,n);
        }else emitted(input,output,n,i);
    }
}
"""
    lib=folder/('gate.dylib' if src==GATE else 'swish.dylib')
    subprocess.run(['clang++','-std=c++17','-O2','-ffp-contract=off','-dynamiclib','-x','c++',
                    '-','-o',str(lib)],input=code.encode(),check=True)
    fn=ctypes.CDLL(str(lib)).run
    fn.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_int]
    fn.restype=None
    return fn


def main():
    torch.set_num_threads(1)
    prior=json.loads((ROOT/'evidence/round107/results.json').read_bytes())
    assert runtime(BASE/'before')==prior['runtime']
    current=runtime(ROOT)
    assert current==runtime(BASE/'unpacked')
    assert {f for f,h in current.items() if prior['runtime'].get(f)!=h}=={'cuda_subset.py'}
    for kind in ('source','wheel'):
        log=(OUT/f'parser-{kind}.log').read_text()
        assert 'Ran 43 tests' in log and 'OK (skipped=15)' in log
    assert json.loads((OUT/'before.json').read_bytes())=={'rejected':2}
    with tempfile.TemporaryDirectory() as tmp:
        ops=[compile_fixture(src,Path(tmp)) for src in (GATE,SWISH)]
        def apply(index,x):
            assert x.device.type=='cpu' and x.dtype==torch.float32
            flat=x.contiguous().view(-1)
            buf=torch.full((2,len(flat)+128),-41.)
            for reference in (0,1):
                ops[index](flat.data_ptr(),buf[reference].data_ptr(),len(flat),reference)
            assert torch.equal(buf[0],buf[1]) and (buf[:,len(flat):]==-41.).all()
            return buf[0,:len(flat)].view_as(x)
        rows=[]
        for tag,a in inputs():
            x=torch.from_numpy(a.reshape(-1))
            if tag=='synthetic':
                x=x*4
            for i,op in enumerate((torch.nn.functional.hardsigmoid,torch.nn.functional.hardswish)):
                y=apply(i,x)
                gold=op(x)
                torch.testing.assert_close(y,gold,rtol=3e-7,atol=1e-7)
                rows.append(dict(n=x.numel(),kind=i,tag=tag,max_abs=float((y-gold).abs().max())))
        weights=BASE/'mobilenet_v3_small-047dcff4.pth'
        photo=ROOT/'.cache/ports/sailboat.png'
        hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (weights,photo)}
        assert hashes[weights.name]=='047dcff4addef86ea5bc2eff13c9614dc11f47ab1160d0a71a25e7db994f4e1f'
        assert hashes[photo.name]=='fb3e0641b48aa7984f470d14342f2f53b44d9efafc0910100da96b67cd236284'
        model=torchvision.models.mobilenet_v3_small(weights=None)
        model.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True))
        model.eval()
        with Image.open(photo) as im:
            image=torchvision.models.MobileNet_V3_Small_Weights.IMAGENET1K_V1.transforms()(im.convert('RGB'))
        batch=torch.stack([image,image.flip(-1)])
        calls=[0,0]
        def activation(module,x):
            i=int(isinstance(module,torch.nn.Hardswish))
            calls[i]+=1
            y=apply(i,x)
            return x.copy_(y) if module.inplace else y
        with torch.inference_mode():
            ref=model(batch)
            with patch.object(torch.nn.Hardswish,'forward',activation),patch.object(torch.nn.Hardsigmoid,'forward',activation):
                actual=model(batch)
        error=float((actual-ref).norm()/ref.norm())
        assert calls==[9,19] and error<1e-4
        top=actual.topk(5).indices
        assert torch.equal(top,ref.topk(5).indices)
        report=dict(device='cpu',host_compiled_bodies_only=True,runtime=current,torchvision=torchvision.__version__,
                    torch=torch.__version__,hashes=hashes,sites=calls,top5=top.tolist(),logit_l2=error,rows=rows,
                    exact_body_pairs=True,parser_passed_per_tree=28,skipped_per_tree=15,previous_rejections=2)
        (ROOT/'evidence/round108/host.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        print(len(rows),error,top.tolist(),max(row['max_abs'] for row in rows))


if __name__=='__main__':
    main()
