"""Single-image reconstruction, pinned TripoSR architecture. See TripoSR-LICENSE.
Adapted for inference from VAST-AI-Research/TripoSR 107cefdc244c.
"""
import hashlib
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn
from torch.nn import functional as F
from metalport.attention import flash_attn_func

ROOT = Path(__file__).resolve().parent
CACHE = ROOT/".cache/tripo"
DIGEST = "429e2c6b22a0923967459de24d67f05962b235f79cde6b032aa7ed2ffcd970ee"
RADIUS = .87


def weights():
    path = CACHE/"model.ckpt"
    with path.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=DIGEST:
            raise ValueError("Unexpected TripoSR checkpoint")
    return torch.load(path,map_location="cpu",weights_only=True,mmap=True)


def image_tensor(path):
    """Composite a cutout on mid-gray, or accept an already prepared RGB image."""
    with Image.open(path) as image:
        a = np.asarray(ImageOps.exif_transpose(image).convert("RGBA"))
    if a[...,3].min()<255:
        y,x=np.nonzero(a[...,3])
        if len(x)==0 or min(np.ptp(x),np.ptp(y))<2:
            raise ValueError("Empty or tiny foreground")
        # Reproduce upstream's exclusive crop and two successive square pads.
        a=a[y.min():y.max(),x.min():x.max()]
        side=max(a.shape[:2])
        for size in (side,int(side/.85)):
            dh,dw=size-a.shape[0],size-a.shape[1]
            a=np.pad(a,((dh//2,dh-dh//2),(dw//2,dw-dw//2),(0,0)))
        a=a.astype(np.float32)/255
        a=((a[...,:3]*a[...,3:]+.5*(1-a[...,3:]))*255).astype(np.uint8)
    x=torch.from_numpy(a[...,:3].copy()).permute(2,0,1).float()[None]/255
    return F.interpolate(x,(512,512),mode="bilinear",align_corners=False,antialias=True).contiguous()


class CrossBlock(nn.Module):
    def __init__(self):
        super().__init__()
        for i,context in ((1,1024),(2,768)):
            self.add_module(f"norm{i}",nn.LayerNorm(1024))
            attn=nn.Module()
            attn.to_q=nn.Linear(1024,1024,bias=False)
            attn.to_k=nn.Linear(context,1024,bias=False)
            attn.to_v=nn.Linear(context,1024,bias=False)
            attn.to_out=nn.Sequential(nn.Linear(1024,1024))
            self.add_module(f"attn{i}",attn)
        self.norm3=nn.LayerNorm(1024)
        self.ff=nn.Module()
        gate=nn.Module()
        gate.proj=nn.Linear(1024,8192)
        self.ff.net=nn.ModuleList([gate,nn.Identity(),nn.Linear(4096,1024)])

    @staticmethod
    def attention(layer,x,context=None):
        kv=x if context is None else context
        q,k,v=[t.unflatten(-1,(16,64)) for t in (layer.to_q(x),layer.to_k(kv),layer.to_v(kv))]
        return layer.to_out(flash_attn_func(q,k,v).flatten(2))

    def forward(self,x,context):
        x=x+self.attention(self.attn1,self.norm1(x))
        x=x+self.attention(self.attn2,self.norm2(x),context)
        value,gate=self.ff.net[0].proj(self.norm3(x)).chunk(2,-1)
        return x+self.ff.net[2](value*F.gelu(gate))


class TripoSR(nn.Module):
    def __init__(self):
        super().__init__()
        from transformers import ViTConfig, ViTModel
        self.image_tokenizer=nn.Module()
        self.image_tokenizer.model=ViTModel(ViTConfig(layer_norm_eps=1e-12))
        self.tokenizer=nn.Module()
        self.tokenizer.embeddings=nn.Parameter(torch.empty(3,1024,32,32))
        b=self.backbone=nn.Module()
        b.norm=nn.GroupNorm(32,1024,eps=1e-6)
        b.proj_in=nn.Linear(1024,1024)
        b.transformer_blocks=nn.ModuleList(CrossBlock() for _ in range(16))
        b.proj_out=nn.Linear(1024,1024)
        self.post_processor=nn.Module()
        self.post_processor.upsample=nn.ConvTranspose2d(1024,40,2,stride=2)
        self.decoder=nn.Module()
        layers=[]
        for i in range(9):
            layers.extend([nn.Linear(64 if i else 120,64),nn.SiLU()])
        self.decoder.layers=nn.Sequential(*layers,nn.Linear(64,4))

    def encode(self,image):
        if torch.is_grad_enabled() or self.training or image.shape!=(1,3,512,512):
            raise ValueError("Expected eval mode and one preprocessed RGB image in inference mode")
        image=(image-self.mean)/self.std
        vit=self.image_tokenizer.model
        return vit(image.to(vit.dtype),interpolate_pos_encoding=True).last_hidden_state

    def forward(self,image):
        b=self.backbone
        context=self.encode(image).to(b.proj_in.weight.dtype)
        residual=self.tokenizer.embeddings.flatten(2).permute(1,0,2).reshape(1,1024,-1)
        x=b.proj_in(b.norm(residual).transpose(1,2).to(context.dtype))
        for block in b.transformer_blocks:
            x=block(x,context)
        x=b.proj_out(x).float().transpose(1,2)+residual
        return self.post_processor.upsample(x.reshape(1024,3,32,32).transpose(0,1)).contiguous()

    def query(self,planes,xyz):
        """Normalized coordinates in [-1,1]. Return raw density and color logits."""
        grid=torch.stack([xyz[:,[0,1]],xyz[:,[0,2]],xyz[:,[1,2]]])[:,None]
        features=F.grid_sample(planes,grid,mode="bilinear",align_corners=False)
        features=features[:,:,0].permute(2,0,1).reshape(len(xyz),-1)
        return self.decoder.layers(features.to(self.decoder.layers[0].weight.dtype)).float()


def load_model(device="mps",mode="fp32",state=None):
    if mode not in ("fp32","backbone","mixed","half"):
        raise ValueError(mode)
    with torch.device("meta"):
        net=TripoSR()
    net.load_state_dict(weights() if state is None else state,strict=True,assign=True)
    # ViT registers a non-persistent position buffer in some transformers versions.
    for name,t in net.named_buffers():
        if t.is_meta:
            raise RuntimeError(f"Uninitialized ViT buffer {name}")
    net.register_buffer("mean",torch.tensor([.485,.456,.406]).view(1,3,1,1),persistent=False)
    net.register_buffer("std",torch.tensor([.229,.224,.225]).view(1,3,1,1),persistent=False)
    if mode!="fp32":
        net.backbone.transformer_blocks.half()
        net.backbone.proj_in.half()
        net.backbone.proj_out.half()
    if mode in ("mixed","half"):
        net.decoder.half()
    if mode=="half":
        net.image_tokenizer.half()
    return net.eval().to(device)


def volume(net,planes,size,chunk=262144,*,separable=True,fused=False):
    """Return the complete activated density field in x,y,z order."""
    from metalport.triplane import project_grid,grid_slabs,silu_slabs
    if chunk<1 or size<2:
        raise ValueError("Invalid chunk or grid size")
    values=[]
    if separable:
        first=net.decoder.layers[0]
        terms=project_grid(planes,first.weight,first.bias,size)
        if fused and first.weight.dtype!=torch.float16:
            raise ValueError("Fused activation needs an FP16 decoder")
        rest=net.decoder.layers[2 if fused else 1:]
        iterator=silu_slabs if fused else grid_slabs
        for slab in iterator(terms,chunk):
            values.append(rest(slab.to(first.weight.dtype))[:,0].float().contiguous())
    else:
        axis=torch.linspace(-1,1,size,device=planes.device)
        for a in axis.split(max(1,chunk//size**2)):
            xyz=torch.stack(torch.meshgrid(a,axis,axis,indexing="ij"),-1)
            values.append(net.query(planes,xyz.reshape(-1,3))[:,0].contiguous())
    return (torch.cat(values).reshape(size,size,size)-1).exp()
