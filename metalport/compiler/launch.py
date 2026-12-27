"""Bounded, transactional MPS launch of a compiler-generated kernel."""
from functools import lru_cache
from math import prod, isfinite
from threading import RLock
from weakref import WeakKeyDictionary

import numpy as np
import torch

from ..runtime import record, check_inference, Unsupported
from .ir import ORDERED_COMPLETE, require


@lru_cache(maxsize=48)
def shader(source):
    try:
        return torch.mps.compile_shader(source).mp_run
    except (RuntimeError,SyntaxError) as exc:
        raise Unsupported('Generated shader rejected by Metal: '+str(exc)[:450]) from exc


# Keep only the most recent specialization while its owning kernel is
# alive. Large modules can cycle through more functions than the shared
# source LRU holds. Never retain a buffer or an invocation here.
_live_shaders=WeakKeyDictionary()
_shader_lock=RLock()


def pipeline(kernel,source):
    with _shader_lock:
        cached=_live_shaders.get(kernel)
        if cached is not None and cached[0]==source:
            return cached[1]
    result=shader(source)
    with _shader_lock:
        _live_shaders[kernel]=(source,result)
    return result


def fit_threadgroup(op, source, block):
    """Ask Metal to budget registers for the original CUDA block if needed."""
    lanes = prod(block)
    limit = getattr(op, 'max_threads_per_threadgroup', None)
    if not isinstance(limit, int) or lanes <= limit:
        return op
    # Reducing physical dimensions would change lane IDs and barrier semantics.
    # Recompile before dispatch, leaving the ordinary pipeline available for
    # smaller blocks. shader() caches the variant by source and lane count.
    entry = 'kernel void mp_run('
    require(source.count(entry) == 1, 'Missing or ambiguous Metal entry point')
    attribute = f'[[max_total_threads_per_threadgroup({lanes})]] '
    tuned = shader(source.replace(entry, attribute + entry, 1))
    require(lanes <= tuned.max_threads_per_threadgroup,
            'Requested block exceeds the specialized Metal pipeline limit')
    record('compiler/threadgroup_specialization')
    return tuned


def geometry(value):
    require(type(value) in (list,tuple) and 1<=len(value)<=3
            and all(type(x) is int and 0<x<2**31 for x in value),'Invalid launch geometry')
    return tuple(value)+(1,)*(3-len(value))


def run(kernel,grid,block,args,*,full,shared_mem,_trial=False,temporary=None,fresh_outputs=None):
    kernel, shared_mem = kernel.storage_plan(shared_mem)
    source=kernel.specialized(shared_mem)
    grid,block=geometry(grid),geometry(block)
    require(not torch.is_grad_enabled() and not torch.is_autocast_enabled('mps'),
            'Use inference mode without autocast')
    require(prod(block)<=kernel.max_threads and block[2]<=64 and prod(grid)*prod(block)<=2**26
            and max(grid[1:])<=65535 and len(args)==len(kernel.parameters),'Invalid launch')
    require(not kernel.required_block or block==kernel.required_block,"PTX required block size mismatch")
    require(not kernel.warps or block==(kernel.warps*32,1,1),'Triton launch warp mismatch')
    metadata,scatter=[],[]
    if kernel.grouped_inputs:
        require(temporary is None,'Cannot pack temporary buffers')
    if kernel.pointer_outputs:
        from .tables import validate_offsets
        require(not kernel.textures and temporary is None and fresh_outputs is None)
        args=list(args)
        for slot,src in kernel.pointer_outputs:
            args[slot]=validate_offsets(args[slot],args[src])
    if kernel.segments:
        from .tables import pack
        require(not full and temporary is None and fresh_outputs is None,'Table launches require initialized buffers')
        args,metadata,scatter=pack(kernel,args)
    if kernel.textures:
        from .textures import bind as bind_textures
        args,descs=bind_textures(args,kernel.textures)
        metadata.extend(descs)
    arenas={}
    params=[]
    pending=[]
    coverage=[]
    storage={}
    packed=np.zeros(len(args),dtype=np.int64) if len(args)>16 or kernel.packed_sizes else None
    def bind(tensor, count):
        params.append(tensor)
        if not kernel.packed_sizes:
            params.append(count)

    for index,((role,kind),v) in enumerate(zip(kernel.parameters,args)):
        if role=='unused':
            require(v is None or (type(v) is torch.Tensor and v.is_mps),'Expected an MPS tensor or null')
            continue
        if role=='scalar':
            if kind=='i1':
                require(type(v) is bool,'Expected bool scalar')
                v=int(v)
            if kind=='i16':
                require(type(v) in (np.int16,np.uint16),'Expected a typed short scalar')
                v=int(v)
            if kind=='i8':
                require(type(v) in (np.int8,np.uint8),'Expected a typed byte scalar')
                v=int(v)
            if kind=='double':
                require(type(v) in (float,np.float64) and isfinite(v),'Expected a finite binary64 scalar')
                v=np.float64(v).view(np.int64)
                kind='i64'
            if kind=='float':
                require(type(v) in (float,np.float32) and isfinite(v) and abs(v)<=3.40282346e38,
                        'Expected a finite FP32 scalar')
                if packed is None:
                    params.append(float(v))
                else:
                    packed[index]=np.float32(v).view(np.uint32)
            elif kind=='i64':
                require(type(v) in (int,np.int64,np.uint64) and -2**63<=int(v)<2**63,'Expected int64 scalar')
                if packed is None:
                    params.append(torch.tensor([int(v)],dtype=torch.int64,device='mps'))
                else:
                    packed[index]=int(v)
            else:
                require(type(v) in (int,np.int32) and -2**31<=v<2**31,'Expected an int32 scalar')
                if packed is None:
                    params.append(int(v))
                else:
                    packed[index]=int(v)
            continue
        if (kind=='i32' and index in kernel.byte_packets and type(v) is torch.Tensor
                and v.dtype in (torch.int8,torch.uint8)):
            require(role in ('read','write','inout') and temporary is None and v.is_mps
                    and v.layout==torch.strided and not v.is_nested and v.is_contiguous()
                    and not v.is_neg() and v.storage_offset()%4==0 and v.numel()%4==0,
                    'Expected aligned four-byte packets')
            v=v.view(-1).view(torch.int32)
        require(type(v) is torch.Tensor and v.is_mps and v.layout==torch.strided and not v.is_nested
                and (v.dtype in (torch.uint8,torch.int8,torch.bool) if kind=='i8' else v.dtype=={'float':torch.float32,'i32':torch.int32,'i64':torch.int64,'half':torch.float16,'bfloat':torch.bfloat16}[kind]) and not v.is_neg()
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
        if index in kernel.narrow_cas:
            require(((v==-1)|((v>=0)&(v<0xffffffff))).all().item(),'Expected uint32 keys or empty -1 slots')
        if kernel.packed_sizes:
            packed[index]=v.numel()
        if temporary is not None and v in temporary:
            # Combine the shadow and data planes only inside this launch.
            require(not full and kind=='i32' and role in ('write','inout','read'))
            flags=temporary[v]
            require(flags.shape==v.shape and flags.dtype==v.dtype and flags.device==v.device)
            source=f'#define MP_TEMP_{index}\n'+source
            buf=torch.cat((v,flags))
            bind(buf,v.numel())
            if role!='read':
                params.append(torch.zeros(v.numel(),device=v.device,dtype=torch.int32))
                pending.extend([(v,buf[:v.numel()],None),(flags,buf[v.numel():],None)])
        elif index in kernel.snapshot_slots:
            require(role=='inout' and not full and not temporary and not fresh_outputs
                    and (not v.is_inference() or torch.is_inference_mode_enabled()),
                    'Expected an initialized reduction target')
            # Preserve the load phase independently of store scheduling.
            buf=torch.cat((v.reshape(-1),v.reshape(-1)))
            bind(buf,v.numel())
            params.append(torch.zeros(2*v.numel(),device=v.device,dtype=torch.int32))
            pending.append((v,buf[:v.numel()].view_as(v),None))
        elif role=='atomic':
            require(not full,'Atomic output must start initialized')
            require(not v.is_inference() or torch.is_inference_mode_enabled(),'Use inference mode')
            if kind=='half' and v.numel()%2:
                # Pad the final atomic word but expose only the logical
                # length to the shader. Never touch adjacent user storage.
                buf=torch.cat((v.reshape(-1),v.new_zeros(1)))
                bind(buf,v.numel())
                pending.append((v,buf[:-1].view_as(v),None))
            else:
                buf=v.clone()
                bind(buf,v.numel())
                pending.append((v,buf,None))
        elif role in ('write','inout'):
            uninitialized=full or (fresh_outputs is not None and v in fresh_outputs)
            fresh=uninitialized and role=='inout'
            if fresh:
                require(temporary is not None and not kernel.warps,'Read/write buffers must start initialized')
                source=f'#define MP_FRESH_{index}\n'+source
            require(not v.is_inference() or torch.is_inference_mode_enabled(),'Use inference mode')
            buf=torch.empty_like(v) if uninitialized else v.clone()
            marks=torch.zeros((2 if fresh else 1)*v.numel(),device=v.device,dtype=torch.int32)
            bind(buf,v.numel())
            params.append(marks)
            pending.append((v,buf,marks[:v.numel()]))
            if uninitialized:
                coverage.append(marks[:v.numel()])
        else:
            if kernel.grouped_inputs:
                parts=arenas.setdefault(kind,[])
                offset=sum(x.numel() for x in parts)
                require(offset+v.numel()<=2**26,'Read arena exceeds size limit')
                packed[index]|=offset<<32
                parts.append(v.view(torch.uint8).flatten() if kind=='i8' else v.flatten())
            else:
                bind(v.clone() if v.storage_offset() else v,v.numel())
    for kind,parts in sorted(arenas.items()):
        params.append(torch.cat(parts))
    if packed is not None:
        params.append(torch.from_numpy(packed).to('mps'))
        record('compiler/packed_scalars')
        if kernel.packed_sizes:
            record('compiler/packed_sizes')
    if kernel.dimensions:
        layout=np.zeros((len(args),16),dtype=np.int32)
        for slot,rank in kernel.dimensions:
            tensor=args[slot]
            require(type(tensor) is torch.Tensor and tensor.ndim==rank and tensor.is_contiguous()
                    and all(0<=v<2**31 for v in (*tensor.shape,*tensor.stride())),'Invalid accessor metadata')
            layout[slot,:rank]=tensor.shape
            layout[slot,8:8+rank]=tensor.stride()
        params.append(torch.from_numpy(layout).to('mps'))
    params.extend(metadata)
    if kernel.scratch_words:
        words=prod(grid)*kernel.scratch_words
        require(0<words<=2**24,'Shared scratch exceeds 64 MiB')
        params.append(torch.empty(words,dtype=torch.int32,device='mps'))
        record('compiler/shared_spill')
    flag=torch.zeros(1,device='mps',dtype=torch.int32)
    if kernel.warps and not _trial and 'mp_mma(' in source:
        from ..runtime import _active
        state=_active.get()
        if state and state[3] is not None and not any(role=='atomic' for role,_ in kernel.parameters):
            source=_choose_matrix(state[3],kernel,grid,block,args)
    if kernel.ordered_grid:
        require(prod(grid)*prod(block)<=65536 and not full and temporary is None
                and not fresh_outputs,'Ordered grid needs initialized buffers and at most 65536 lanes')
        params.append(torch.tensor([*block,*grid],dtype=torch.int32,device='mps'))
        grid=block=(1,1,1)
        record('compiler/ordered_grid')
    op=fit_threadgroup(pipeline(kernel,source),source,block)
    op(*params,flag,threads=tuple(a*b for a,b in zip(grid,block)),group_size=block)
    error=flag.item()
    if kernel.ordered_grid:
        # Never commit partial results if the sole lane stopped without
        # reporting either a fault or normal completion.
        require(error != 0, 'Incomplete ordered grid')
        error &= ~ORDERED_COMPLETE
    require(not error,'Metal launch rejected: '+', '.join(msg for bit,msg in (
        (1,'out of bounds'),(2,'overlapping writes'),(4,'integer domain'),(8,'step limit'),
        (16,'shared-memory hazard'),(32,'divergent barrier'),(64,'invalid or divergent shuffle'),(128,'wide arithmetic range'),(256,'uninitialized temporary read'),(512,'device assertion')) if error&bit))
    require(all(t.bool().all().item() for t in coverage),'Incomplete output coverage')
    for target,buf,_ in pending:
        if target.dtype==torch.bool:
            require(not (buf.view(torch.uint8)>1).any().item(),'Invalid boolean representation')
    for target,buf,_ in pending:
        target.copy_(buf)
    for target,buf in scatter:
        target.copy_(buf)
    if not _trial:
        record('compiler/llvm_metal')


@lru_cache(maxsize=2)
def _native_layout(kind):
    """The physical 8x8 fragment ordering is device dependent. Measure it first."""
    code="""
    #include <metal_stdlib>
    #include <metal_simdgroup_matrix>
    using namespace metal;
    kernel void inspect_layout(device float *x,device half *y,device int *ok,
                                uint lane [[thread_index_in_simdgroup]]) {
        simdgroup_float8x8 a;
        simdgroup_half8x8 b;
        simdgroup_load(a,x,8);
        simdgroup_load(b,y,8);
        uint row=(lane&16u)/4+(lane&6u)/2, pair=(lane&8u)/4+(lane&1u);
        float i=float(row*8+pair*2);
        ok[lane]=int(a.thread_elements()[0]==i && a.thread_elements()[1]==i+1
                  && b.thread_elements()[0]==i && b.thread_elements()[1]==i+1);
    }
    """
    try:
        x=torch.arange(64,dtype=torch.float32,device='mps')
        ok=torch.zeros(32,dtype=torch.int32,device='mps')
        layout=torch.mps.compile_shader(code.replace('half',kind))
        layout.inspect_layout(x,x.to(torch.bfloat16 if kind=='bfloat' else torch.float16),ok,threads=32,group_size=32)
        return ok.sum().item()==32
    except RuntimeError:
        return False


def _choose_matrix(choices,kernel,grid,block,args):
    from dataclasses import replace
    from statistics import median
    from time import perf_counter
    from .tile import matrix_source
    kind='bfloat' if matrix_source('bfloat') in kernel.source else 'half'
    MMA=matrix_source(kind)
    MATRIX=matrix_source(kind,True)

    sig=tuple((tuple(t.shape),str(t.dtype),t.storage_offset()) if type(t) is torch.Tensor else t for t in args)
    key=('compiler/mma',kernel.source,grid,block,sig)
    if key not in choices.cache:
        if len(choices.cache)>=choices.limit or MMA not in kernel.source or not _native_layout(kind):
            return kernel.source
        programs=(kernel,replace(kernel,source=kernel.source.replace(MMA,MATRIX)))
        slots=[j for j,(role,_) in enumerate(kernel.parameters) if role=='write']
        samples=[list(args),list(args)]
        for trial in samples:
            for j in slots:
                trial[j]=torch.empty_like(args[j])
        times=[[],[]]
        report=dict(op='compiler/mma',dtype=kind,grid=grid,block=block,reference='shuffle',candidate='matrix')
        selected=False
        try:
            for repeat in range(9):
                for i in ((0,1) if repeat%2==0 else (1,0)):
                    torch.mps.synchronize()
                    start=perf_counter()
                    run(programs[i],grid,block,samples[i],full=True,shared_mem=0,_trial=True)
                    torch.mps.synchronize()
                    if repeat:
                        times[i].append((perf_counter()-start)*1000)
                require(all(torch.equal(samples[0][j],samples[1][j]) for j in slots),
                        'Matrix variants differ')
            ratios=[median(times[0][i:i+4])/median(times[1][i:i+4]) for i in (0,4)]
            selected=min(ratios)>=1.05
            report.update(exact=True,speedups=ratios,warm_ms=times)
        except (RuntimeError,Unsupported) as exc:
            report['rejected']=str(exc)[:180]
        choices.cache[key]=selected
        report['selected']='matrix' if selected else 'shuffle'
        choices.reports.append(report)
    if choices.cache[key]:
        record('compiler/native_mma')
        return kernel.source.replace(MMA,MATRIX)
    return kernel.source
