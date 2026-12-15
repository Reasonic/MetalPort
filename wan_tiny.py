"""Streaming MLX decoder for madebyollin/taehv's Wan 2.1 checkpoint."""
from pathlib import Path
import hashlib
import numpy as np
import torch
from wan_mlx import mx

WEIGHTS = Path(".cache/ports/taew2_1.pth")
DIGEST = "d26151e76cdc2c9424bef988de874b33d9a53f30ef3060cd556c429c469c797e"


def verify_weights():
    if hashlib.sha256(WEIGHTS.read_bytes()).hexdigest()!=DIGEST:
        raise ValueError("Incorrect taew2_1 checkpoint")


def weights():
    verify_weights()
    state = torch.load(WEIGHTS,map_location="cpu",weights_only=True)
    return {k[8:]:v.float() for k,v in state.items() if k.startswith("decoder.")}


class TinyDecoder:
    """Input is one normalized BCTHW diffusion latent. Preserve history across chunks."""
    def __init__(self):
        self.params = {}
        for key,value in weights().items():
            if value.ndim==4:
                value = value.permute(0,2,3,1)
            self.params[key] = mx.array(value.contiguous().numpy(),dtype=mx.float16)
        mx.eval(self.params)

    def conv(self,x,prefix):
        w = self.params[prefix+".weight"]
        y = mx.conv2d(x,w,padding=w.shape[1]//2)
        bias = self.params.get(prefix+".bias")
        return y if bias is None else y+bias

    def stream(self,x,memory):
        x = mx.maximum(self.conv(3*mx.tanh(x/3),"1"),0)
        for base in (3,9,15):
            for i in range(base,base+3):
                prev = memory.get(i)
                if prev is None:
                    prev = mx.zeros_like(x[:1])
                delayed = mx.concatenate([prev,x[:-1]],axis=0)
                memory[i] = mx.contiguous(x[-1:])
                h = mx.concatenate([x,delayed],axis=-1)
                for j in (0,2,4):
                    h = self.conv(h,f"{i}.conv.{j}")
                    if j<4:
                        h = mx.maximum(h,0)
                x = mx.maximum(x+h,0)
            # The pointwise temporal projection commutes with nearest spatial expansion.
            n,h,w,c = x.shape
            x = self.conv(x,f"{base+4}.conv")
            x = x.reshape(n,h,w,-1,c).transpose(0,3,1,2,4).reshape(-1,h,w,c)
            x = mx.broadcast_to(x[:,:,None,:,None,:],(x.shape[0],h,2,w,2,c)).reshape(-1,h*2,w*2,c)
            x = self.conv(x,str(base+5))
        return mx.clip(self.conv(mx.maximum(x,0),"22"),0,1)

    def decode(self,z,chunk=1):
        if z.ndim!=5 or z.shape[:2]!=(1,16) or min(z.shape)<1 or chunk<1:
            raise ValueError("Expected [1,16,T,H,W] and a positive chunk length")
        z = z[0].permute(1,2,3,0).cpu().contiguous().numpy()
        out = np.empty((4*len(z)-3,z.shape[1]*8,z.shape[2]*8,3),dtype=np.uint8)
        memory = {}
        for start in range(0,len(z),chunk):
            x = mx.array(z[start:start+chunk],dtype=mx.float16)
            y = self.stream(x,memory)
            if not start:
                y = y[3:]
            valid = mx.all(mx.isfinite(y))
            frames = mx.round(y.astype(mx.float32)*255).astype(mx.uint8)
            mx.eval(frames,valid,memory)
            if not valid.item():
                raise ValueError("Nonfinite tiny decoder output")
            first = max(0,start*4-3)
            out[first:first+len(frames)] = np.asarray(frames)
        return out


def reference(z):
    """Independent parallel PyTorch evaluation for a small fixture."""
    import torch.nn.functional as F
    state = weights()
    def conv(x,p):
        w=state[p+".weight"]
        return F.conv2d(x,w,state.get(p+".bias"),padding=w.shape[-1]//2)
    x = conv(torch.tanh(z[0].transpose(0,1)/3)*3,"1").relu()
    for base in (3,9,15):
        for i in range(base,base+3):
            past = F.pad(x[:-1],(0,0,0,0,0,0,1,0))
            v = torch.cat([x,past],1)
            for j in (0,2,4):
                v = conv(v,f"{i}.conv.{j}")
                if j!=4:
                    v = v.relu()
            x = (x+v).relu()
        x = F.interpolate(x,scale_factor=2,mode="nearest")
        x = conv(x,f"{base+4}.conv").reshape(-1,*x.shape[1:])
        x = conv(x,str(base+5))
    return conv(x.relu(),"22")[3:].clamp(0,1).permute(0,2,3,1).numpy()
