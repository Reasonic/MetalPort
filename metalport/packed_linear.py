"""Resident block-scaled FP8 weights with on-demand decoding in Metal registers."""
from functools import lru_cache
from pathlib import Path

import torch
from torch.nn import functional as F

from .runtime import Unsupported, check_inference, record
from .spatial import _base


@lru_cache(maxsize=2)
def _kernel(e5):
    text=Path(__file__).with_suffix('.metal').read_text()
    return torch.mps.compile_shader(f'#define E5 {int(e5)}\n'+text).project


@lru_cache(maxsize=4)
def _reuse_kernel(e5, width):
    text = Path(__file__).with_name("packed_reuse.metal").read_text()
    config = f"#define E5 {int(e5)}\n#define REUSE {width}\n"
    return torch.mps.compile_shader(config + text).project


def _tile(tokens, rows, reuse):
    """Keep row pairs in a single scale block and cap each lane at eight float4 sums."""
    if type(reuse) is not bool:
        raise Unsupported("Expected a Boolean FP8 reuse option")
    if not reuse or tokens == 1 or rows % 2:
        return 1
    return 2 if tokens == 2 else 4


class BlockFP8Linear:
    """FP32 inference with multiplicative scales on 128-by-128 FP8 tiles."""
    def __init__(self, weight, scale, device='mps'):
        target=torch.device(device)
        if (target.type!='mps' or target.index not in (None,0)
                or not all(isinstance(t,torch.Tensor) and t.is_cpu and t.layout==torch.strided
                           and t.ndim==2 and t.is_contiguous() and not t.is_neg() and not t.requires_grad
                           and 0<t.numel()<2**31 for t in (weight,scale))
                or weight.dtype not in (torch.float8_e4m3fn,torch.float8_e5m2)
                or scale.dtype!=torch.float32):
            raise Unsupported("Expected contiguous CPU FP8 weights and FP32 scales for MPS inference")
        rows,width=weight.shape
        if width%128 or scale.shape!=((rows+127)//128,width//128):
            raise Unsupported("Expected complete 128-column blocks and matching scale grid")
        self.e5=weight.dtype==torch.float8_e5m2
        codes=weight.view(torch.uint8)
        limit=torch.finfo(torch.float32).max/torch.finfo(weight.dtype).max
        if (not ((scale>0)&(scale<limit)).all() or
                ((codes&127)>=(124 if self.e5 else 127)).any()):
            raise Unsupported("Expected finite codes and positive non-overflowing scales")
        self.codes=_base(codes.to(target,copy=True))
        self.scale=_base(scale.to(target,copy=True))
        record('fp8/packed_load')

    @property
    def nbytes(self):
        return self.codes.nbytes+self.scale.nbytes

    def __call__(self, x, *, reuse=False):
        """Set reuse=True to share decoded weights and activations across a tile."""
        rows,width=self.codes.shape
        if (not isinstance(x,torch.Tensor) or x.device!=self.codes.device or x.dtype!=torch.float32
                or x.ndim!=2 or x.shape[1]!=width or x.layout!=torch.strided or x.is_neg()
                or x.requires_grad or not 0<x.numel()<2**31 or x.size(0)*rows>=2**26
                or torch.is_autocast_enabled('mps')):
            raise Unsupported("Expected a matching FP32 activation matrix on MPS")
        check_inference('fp8/packed_linear',x)
        tokens = x.size(0)
        group = _tile(tokens, rows, reuse)
        out = x.new_empty((tokens, rows))
        args = (_base(x), self.codes, self.scale, out, rows, width // 128)
        if group == 1:
            _kernel(self.e5)(*args, threads=out.numel()*32, group_size=32)
        else:
            groups = (tokens + group - 1) // group
            _reuse_kernel(self.e5, group)(
                *args, tokens, threads=groups*(rows//2)*32, group_size=32
            )
            record('fp8/packed_reuse')
        record('fp8/packed_linear')
        return out


class PackedGatedMLP:
    """Load just one gated expert without building expanded parameter tensors."""
    def __init__(self,path,names,scale_names,hidden,device='mps'):
        from safetensors import safe_open
        if (not all(type(seq) in (list,tuple) and len(seq)==3 and all(type(k) is str and k for k in seq)
                    for seq in (names,scale_names)) or len(set((*names,*scale_names)))!=6
                or type(hidden) is not int or hidden<1):
            raise Unsupported("Expected distinct gate, up and down keys with three scale keys")
        with safe_open(str(path),framework='pt',device='cpu') as checkpoint:
            gate,up,down=[checkpoint.get_slice(k).get_shape() for k in names]
            if len(gate)!=2 or gate[1]!=hidden or up!=gate or down!=gate[::-1]:
                raise Unsupported("Incompatible packed expert dimensions")
            self._init_layers(checkpoint.get_tensor,names,scale_names,device)

    def _init_layers(self,read,names,scale_names,device):
        self.layers=tuple(BlockFP8Linear(read(k),read(s),device)
                          for k,s in zip(names,scale_names))

    @classmethod
    def _from_bank(cls,state,keys,specs,device):
        model=cls.__new__(cls)
        model._init_layers(state.__getitem__,keys,[specs[k][0] for k in keys],device)
        return model

    @property
    def nbytes(self):
        return sum(t.nbytes for t in self.layers)

    def __call__(self, x, *, reuse=False):
        gate,up,down=self.layers
        return down(F.silu(gate(x, reuse=reuse)) * up(x, reuse=reuse), reuse=reuse)
