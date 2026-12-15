# Copyright (c) OpenMMLab. All rights reserved. See BasicVSR-LICENSE.
# Adapted from ckkelvinchan/BasicVSR_PlusPlus bbd417c6ac3b for FP32 4x inference.
# Replaced MMCV/MMEditing, device-specific cache logic and mutable mirror detection.
"""BasicVSR++ REDS4 with SPyNet and second-order flow-guided deformable alignment."""
from functools import lru_cache
import hashlib
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from metalport.deform import ModulatedDeformConv2d
from metalport.warp import sample_flow
from metalport.guided import guided_deform
from metalport.spatial import flow_warp, shuffle_activation
from metalport.precision import apply_regions, Region

WEIGHTS = Path(__file__).resolve().parent / ".cache/basicvsr.pth"
DIGEST = "db622b2fd4caae0a4c63ab5e54f1cfef7a62a0f3b8ad101aba2eae068d928549"


@lru_cache(maxsize=16)
def _grid(h, w, device, dtype):
    y, x = torch.meshgrid(torch.arange(h,device=device,dtype=dtype),
                          torch.arange(w,device=device,dtype=dtype),indexing="ij")
    return x, y


def warp(x, flow, padding="zeros"):
    h,w = x.shape[-2:]
    gx,gy = _grid(h,w,x.device,x.dtype)
    xy = torch.stack((2*(gx+flow[:,0])/(w-1)-1, 2*(gy+flow[:,1])/(h-1)-1), -1)
    return sample_flow(x, xy, padding)


class FlowBlock(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        for a,b in zip((8,32,64,32,16),(32,64,32,16,2)):
            layer = nn.Sequential()
            layer.add_module("conv", nn.Conv2d(a,b,7,padding=3))
            if b != 2:
                layer.add_module("relu",nn.ReLU())
            layers.append(layer)
        self.basic_module = nn.Sequential(*layers)

    def forward(self, x):
        return self.basic_module(x)


class SPyNet(nn.Module):
    sampler = staticmethod(warp)

    def __init__(self):
        super().__init__()
        self.basic_module = nn.ModuleList(FlowBlock() for _ in range(6))
        for name in ("mean","std"):
            self.register_buffer(name,torch.empty(1,3,1,1))

    def forward(self, ref, supp):
        h,w = ref.shape[-2:]
        ph,pw = (h+31)//32*32,(w+31)//32*32
        def pyramid(x):
            x = F.interpolate(x, (ph,pw), mode="bilinear", align_corners=False)
            levels = [(x-self.mean)/self.std]
            for _ in range(5):
                levels.append(F.avg_pool2d(levels[-1], 2))
            return reversed(levels)
        flow = ref.new_zeros(len(ref),2,ph//32,pw//32)
        for i,(r,s,block) in enumerate(zip(pyramid(ref),pyramid(supp),self.basic_module)):
            if i:
                flow = F.interpolate(flow, scale_factor=2, mode="bilinear", align_corners=True)*2
            flow = flow + block(torch.cat((r,self.sampler(s,flow,"border"),flow),1))
        flow = F.interpolate(flow,(h,w),mode="bilinear",align_corners=False)
        return torch.stack((flow[:,0]*(w/pw),flow[:,1]*(h/ph)),1)


class Residual(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(64,64,3,padding=1)
        self.conv2 = nn.Conv2d(64,64,3,padding=1)

    def forward(self,x):
        return x+self.conv2(F.relu(self.conv1(x)))


class Blocks(nn.Module):
    def __init__(self, channels, count):
        super().__init__()
        self.main = nn.Sequential(nn.Conv2d(channels,64,3,padding=1), nn.LeakyReLU(.1),
                                  nn.Sequential(*(Residual() for _ in range(count))))

    def forward(self,x):
        return self.main(x)


class Align(ModulatedDeformConv2d):
    guided = False

    def __init__(self):
        super().__init__(128,64,3,padding=1,deform_groups=16)
        layers = []
        for c in (196,64,64):
            layers.extend((nn.Conv2d(c,64,3,padding=1),nn.LeakyReLU(.1)))
        self.conv_offset = nn.Sequential(*layers, nn.Conv2d(64,432,3,padding=1))

    def forward(self, last, older, current, f1, f2, cond1, cond2):
        if self.guided:
            pred = self.conv_offset(torch.cat((cond1.half(),current.half(),cond2.half(),f1.half(),f2.half()),1))
            return guided_deform((last,older),(f1,f2),pred,self.weight,self.bias,
                                 limit=10.,deform_groups=self.deform_groups)
        inputs = torch.cat((cond1,current,cond2,f1,f2),1)
        a,b,m = self.conv_offset(inputs).chunk(3,dim=1)
        # Optical flow is x,y. DCNv2 uses interleaved y,x for each point.
        def offset(residual,flow):
            return 10*residual.tanh()+flow.flip(1).repeat(1,72,1,1)
        offsets = torch.cat((offset(a,f1),offset(b,f2)),1)
        return super().forward(torch.cat((last,older),1), offsets, m.sigmoid())


class Upsample(nn.Module):
    fused = False

    def __init__(self):
        super().__init__()
        self.upsample_conv = nn.Conv2d(64,256,3,padding=1)

    def forward(self,x):
        if self.fused:
            return shuffle_activation(self.upsample_conv(x),2,.1)
        return F.leaky_relu(F.pixel_shuffle(self.upsample_conv(x),2),.1)


class BasicVSRPlusPlus(nn.Module):
    sampler = staticmethod(warp)
    branches = ("backward_1","forward_1","backward_2","forward_2")

    def __init__(self):
        super().__init__()
        self.spynet = SPyNet()
        self.feat_extract = Blocks(3,5)
        self.deform_align = nn.ModuleDict({name:Align() for name in self.branches})
        self.backbone = nn.ModuleDict({name:Blocks(64*(i+2),7) for i,name in enumerate(self.branches)})
        self.reconstruction = Blocks(5*64,5)
        self.upsample1 = Upsample()
        self.upsample2 = Upsample()
        self.conv_hr = nn.Conv2d(64,64,3,padding=1)
        self.conv_last = nn.Conv2d(64,3,3,padding=1)

    def half_reconstruction(self):
        """Opt-in speed experiment. Flow, propagation and final residual addition stay FP32."""
        for layer in (self.reconstruction, self.upsample1, self.upsample2, self.conv_hr, self.conv_last):
            layer.half()
        return self

    def optimize(self, *, flow16=True, direct=True, shuffle=True, compact=True):
        """Configure a fresh MPS instance for inference after loading its checkpoint."""
        if self.conv_hr.weight.device.type != "mps" or self.conv_hr.weight.dtype != torch.float32:
            raise ValueError("Expected a fresh FP32 MPS instance")
        if compact and not direct:
            raise ValueError("Compact feature history requires direct FP32 coordinate warping")
        dtype = torch.float16 if compact else torch.float32
        regions = [Region("feat_extract", output=dtype)]
        regions.extend(Region("backbone."+k, output=dtype) for k in self.branches)
        if flow16:
            regions.extend(Region(f"spynet.basic_module.{i}") for i in range(len(self.spynet.basic_module)))
        apply_regions(self,regions)
        self.half_reconstruction()
        for layer in self.deform_align.values():
            layer.conv_offset.half()
            layer.weight = nn.Parameter(layer.weight.half(),requires_grad=False)
            layer.guided = True
        if direct:
            self.sampler = self.spynet.sampler = flow_warp
        self.upsample1.fused = self.upsample2.fused = shuffle
        return self

    def propagate(self,name,features,flow):
        t = len(features[0])
        backwards = name.startswith("backward")
        order = range(t-1,-1,-1) if backwards else range(t)
        last = torch.zeros_like(features[0][0])
        history = []
        prev_flow = None
        for i,idx in enumerate(order):
            if i:
                f1 = flow[:,idx if backwards else idx-1]
                cond1 = self.sampler(last,f1)
                if i >= 2:
                    older = history[-2]
                    f2 = f1 + self.sampler(prev_flow,f1)
                    cond2 = self.sampler(older,f2)
                else:
                    older = torch.zeros_like(last)
                    f2 = torch.zeros_like(f1)
                    cond2 = older
                last = self.deform_align[name](last,older,features[0][idx],f1,f2,cond1,cond2)
                prev_flow = f1
            inputs = torch.cat([branch[idx] for branch in features]+[last],1)
            last = last + self.backbone[name](inputs)
            history.append(last)
        return history[::-1] if backwards else history

    def forward(self,x, *, keep=None):
        """Use all frames for context. Reconstruct only the optional output slice."""
        if x.ndim != 5 or x.shape[2] != 3 or min(x.shape[-2:]) < 64 or min(x.shape[:2]) < 1:
            raise ValueError("Expected [batch,time,3,height,width] with sides >=64")
        if x.dtype != torch.float32 or torch.is_grad_enabled():
            raise ValueError("Requires FP32 RGB in [0,1] and inference mode")
        n,t,c,h,w = x.shape
        if keep is None:
            keep = slice(None)
        if not isinstance(keep, slice) or keep.step not in (1,None):
            raise ValueError("Expected a contiguous slice")
        indices = range(*keep.indices(t))
        if not indices:
            raise ValueError("No output frames selected")
        feats = [self.feat_extract(x.flatten(0,1)).reshape(n,t,64,h,w).unbind(1)]
        forward = backward = None
        if t > 1:
            a,b = x[:,:-1].flatten(0,1),x[:,1:].flatten(0,1)
            backward = self.spynet(a,b).reshape(n,t-1,2,h,w)
            forward = self.spynet(b,a).reshape(n,t-1,2,h,w)
        for name in self.branches:
            flow = backward if name.startswith("backward") else forward
            feats.append(self.propagate(name,feats,flow))
        outputs = []
        for idx in indices:
            local = [seq[idx] for seq in feats]
            y = self.reconstruction(torch.cat(local,1).to(self.conv_hr.weight.dtype))
            y = self.upsample2(self.upsample1(y))
            y = self.conv_last(F.leaky_relu(self.conv_hr(y),.1))
            outputs.append(y.float() + F.interpolate(x[:,idx],scale_factor=4,mode="bilinear",align_corners=False))
        return torch.stack(outputs,1)


def load_model(path=WEIGHTS):
    if hashlib.sha256(Path(path).read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Expected the official BasicVSR++ REDS4 db622b2f checkpoint")
    state = torch.load(path,map_location="cpu",weights_only=True)["state_dict"]
    weights = {k.removeprefix("generator."):v for k,v in state.items() if k != "step_counter"}
    model = BasicVSRPlusPlus()
    model.load_state_dict(weights,strict=True)
    return model.eval()
