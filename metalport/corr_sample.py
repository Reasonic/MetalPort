"""Linear 1D lookup on a B x H x W x D correlation volume."""
from functools import lru_cache
from pathlib import Path

import torch

from .spatial import _base

from .runtime import Adapter, Unsupported, dispatch


def _sample(volume, coords, radius):
    position = coords[:,0].unsqueeze(-1)
    base = position.floor()
    fraction = (position-base).to(volume.dtype)
    offsets = torch.arange(-radius,radius+2,device=volume.device,dtype=torch.int32)
    width = volume.shape[-1]
    # Clamp far-off positions before integer conversion. Every tap is then
    # outside the volume even when the original coordinate exceeded int32.
    index = base.clamp(-radius-2,width+radius+1).int()+offsets
    taps = volume.gather(-1,index.clamp(0,width-1).long())
    taps.masked_fill_((index<0)|(index>=width),0)
    samples = taps[...,:-1]*(1-fraction)+taps[...,1:]*fraction
    return samples.permute(0,3,1,2).contiguous()


@lru_cache(maxsize=1)
def _library():
    return torch.mps.compile_shader(Path(__file__).with_suffix(".metal").read_text())


def _metal(volume, coords, radius):
    b,h,w,d = volume.shape
    out = volume.new_empty((b,2*radius+1,h,w))
    _library().linear_correlation(out,_base(volume),_base(coords),h*w,coords.size(1),d,radius,threads=b*h*w)
    return out


def forward(volume, coords, radius):
    if (not isinstance(volume,torch.Tensor) or not isinstance(coords,torch.Tensor)
            or volume.ndim!=4 or coords.ndim!=4 or min(volume.shape)<1
            or volume.dtype not in (torch.float16,torch.float32) or coords.dtype!=torch.float32
            or volume.device.type not in ('cpu','mps') or volume.device!=coords.device
            or not volume.is_contiguous() or not coords.is_contiguous()
            or coords.shape[1] not in (1,2) or coords[:,0].shape!=volume.shape[:3]
            or type(radius) is not int or not 0<=radius<=128):
        raise Unsupported("Expected contiguous BHW x D volume, FP32 B1HW or B2HW coordinates and radius 0..128")
    b,h,w,d = volume.shape
    if max(volume.numel(),b*h*w*(2*radius+2),d+2*radius+2)>=2**31:
        raise Unsupported("Correlation sampling needs signed 32-bit addressing")
    impl = (Adapter("metal",_metal) if volume.is_mps and volume.dtype==torch.float32 and d<2**24
            else Adapter("torch",_sample))
    result = dispatch("corr_sample1d",impl,volume,coords,radius,
                      output_shape=(b,2*radius+1,h,w))
    return [result]


def backward(*args,**kwargs):
    raise Unsupported("Correlation sampler training is unavailable")
