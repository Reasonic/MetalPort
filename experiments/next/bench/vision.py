"""Independent SigLIP vision tower. Test packed projections at real block inputs."""
from video import root,out
import os
os.environ['PYTORCH_ENABLE_MPS_FALLBACK']='0'
from dense import mx,race
from metalport.mlx_ops import Linear
from experiments.next.projections import PackedProjections
import torch,json,numpy as np
from PIL import Image
from transformers import SiglipVisionModel,SiglipImageProcessor

def run():
    dest=root/'evidence/next/vision.json'
    if dest.exists():return
    folder=root/'.cache/ports/siglip'
    model=SiglipVisionModel.from_pretrained(folder,local_files_only=True,use_safetensors=True).eval().to('mps')
    proc=SiglipImageProcessor.from_pretrained(folder,local_files_only=True)
    inputs=[Image.open(root/'.cache/ports/image/cats.png').convert('RGB')]
    inputs.extend(Image.fromarray(np.load(out/f'reference-{j}.npy')[7]) for j in [2,3])
    pixels=proc(images=inputs,return_tensors='pt').pixel_values.to('mps')
    captures={}
    def save(i):
        def hook(module,inputs):
            assert inputs[0].is_mps
            captures[i]=inputs[0].detach()
        return hook
    blocks=model.vision_model.encoder.layers
    indexes=[0,len(blocks)//2,len(blocks)-1]
    hooks=[blocks[i].self_attn.q_proj.register_forward_pre_hook(save(i)) for i in indexes]
    with torch.inference_mode():
        y=model(pixels).pooler_output
        assert y.is_mps and torch.isfinite(y).all().item()
    for hook in hooks:hook.remove()
    torch.mps.synchronize()
    report={}
    def arr(t):return mx.array(t.detach().cpu().float().numpy()).astype(mx.float16)
    for i in indexes:
        x=arr(captures[i])
        layers=[getattr(blocks[i].self_attn,key+'_proj') for key in 'qkv']
        ops=[Linear(arr(op.weight),arr(op.bias)) for op in layers]
        merged=PackedProjections(mx,*ops)
        mx.eval(x)
        def separate():return mx.concatenate([op(x) for op in ops],axis=-1)
        def combined():return mx.concatenate(merged(x),axis=-1)
        report[i]=dict(shape=x.shape,extra=merged.linear.nbytes,
                       measurements=race(dict(ref=separate,packed=combined),12))
    dest.write_text(json.dumps(report,indent=2))
if __name__=='__main__':run()
