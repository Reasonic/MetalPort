"""Bounded, transactional MPS launch of a compiler-generated kernel."""
from functools import lru_cache
from math import prod, isfinite

import numpy as np
import torch

from ..runtime import record, check_inference, Unsupported
from .ir import require


@lru_cache(maxsize=48)
def shader(source):
    try:
        return torch.mps.compile_shader(source).mp_run
    except RuntimeError as exc:
        raise Unsupported('Generated shader rejected by Metal: '+str(exc)[:450]) from exc


def geometry(value):
    require(type(value) in (list,tuple) and 1<=len(value)<=3
            and all(type(x) is int and 0<x<2**31 for x in value),'Invalid launch geometry')
    return tuple(value)+(1,)*(3-len(value))


def run(kernel,grid,block,args,*,full,shared_mem):
    source=kernel.specialized(shared_mem)
    grid,block=geometry(grid),geometry(block)
    require(not torch.is_grad_enabled() and not torch.is_autocast_enabled('mps'),
            'Use inference mode without autocast')
    require(prod(block)<=1024 and block[2]<=64 and prod(grid)*prod(block)<=2**26
            and max(grid[1:])<=65535 and len(args)==len(kernel.parameters),'Invalid launch')
    require(not kernel.warps or block==(kernel.warps*32,1,1),'Triton launch warp mismatch')
    params=[]
    pending=[]
    storage={}
    for (role,kind),v in zip(kernel.parameters,args):
        if role=='scalar':
            if kind=='float':
                require(type(v) in (float,np.float32) and isfinite(v) and abs(v)<=3.40282346e38,
                        'Expected a finite FP32 scalar')
                params.append(float(v))
            else:
                require(type(v) in (int,np.int32) and -2**31<=v<2**31,'Expected an int32 scalar')
                params.append(int(v))
            continue
        require(type(v) is torch.Tensor and v.is_mps and v.layout==torch.strided and not v.is_nested
                and v.dtype=={'float':torch.float32,'i32':torch.int32,'half':torch.float16,'bfloat':torch.bfloat16}[kind] and not v.is_neg()
                and v.is_contiguous() and not v.requires_grad and 0<v.numel()<=2**26,
                'Expected matching contiguous MPS inference buffers')
        check_inference('compiled kernel',v)
        key=v.untyped_storage().data_ptr()
        start=v.storage_offset()*v.element_size()
        end=start+v.numel()*v.element_size()
        regions=storage.setdefault(key,[])
        require(all(end<=a or start>=b or role==other=='read' for a,b,other in regions),
                'Input or output alias')
        regions.append((start,end,role))
        if role=='atomic':
            require(not full,'Atomic output must start initialized')
            require(not v.is_inference() or torch.is_inference_mode_enabled(),'Use inference mode')
            buf=v.clone()
            params.extend([buf,v.numel()])
            pending.append((v,buf,None))
        elif role=='write':
            require(not v.is_inference() or torch.is_inference_mode_enabled(),'Use inference mode')
            buf=torch.empty_like(v) if full else v.clone()
            marks=torch.zeros(v.numel(),device=v.device,dtype=torch.int32)
            params.extend([buf,v.numel(),marks])
            pending.append((v,buf,marks))
        else:
            params.extend([v.clone() if v.storage_offset() else v,v.numel()])
    flag=torch.zeros(1,device='mps',dtype=torch.int32)
    shader(source)(*params,flag,threads=tuple(a*b for a,b in zip(grid,block)),group_size=block)
    error=flag.item()
    require(not error,'Metal launch rejected: '+', '.join(msg for bit,msg in (
        (1,'out of bounds'),(2,'overlapping writes'),(4,'integer domain'),(8,'step limit'),
        (16,'shared-memory hazard'),(32,'divergent barrier')) if error&bit))
    if full:
        require(all(t.bool().all().item() for _,_,t in pending),'Incomplete output coverage')
    for target,buf,_ in pending:
        target.copy_(buf)
    record('compiler/llvm_metal')
