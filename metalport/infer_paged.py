"""Read-only, planned FlashInfer-style batched decode and prefill on MPS."""
from functools import lru_cache
import math
from pathlib import Path

import torch
from .runtime import Unsupported,check_inference,record


@lru_cache(maxsize=16)
def _library(dtype,bits,split,dense=False,wide=False,tile=None,modifier=None,aux=False,append=False):
    t={torch.float32:'float',torch.float16:'half',torch.bfloat16:'bfloat'}[dtype]
    defines=f'#define T {t}\n#define MASK_BITS {bits}\n#define COMPENSATE {int(dtype==torch.bfloat16)}\n'
    defines+=f'#define SPLIT {int(split)}\n#define DENSE {int(dense)}\n'
    defines+=f'#define WIDE {int(wide)}\n'
    defines+=f'#define CUSTOM {int(modifier is not None)}\n'
    defines+=f'#define MP_APPEND {int(append)}\n'
    defines+=f'#define MP_STATS {int(aux)}\n'
    if modifier is not None:
        defines+='#include <metal_stdlib>\nusing namespace metal;\n#pragma METAL fp math_mode(safe)\n'+modifier+'\n'
    code=Path(__file__).with_suffix('.metal').read_text()
    if tile:
        defines+=f'#define Q_COUNT {tile[0]}\n#define KEY_DIM {tile[1]}\n'
        defines+=f'#define VALUE_DIM {tile[2]}\n'
        if dtype == torch.float32 and not bits and not append:
            defines+='#define MP_UNROLL_VALUES 1\n'
        code+='\n'+Path(__file__).with_name('query_tile.metal').read_text()
    return torch.mps.compile_shader(defines+code)


def _kernel(dtype,bits):
    return _library(dtype,bits,False).batch_read


def _intervals(rows,h,d,limit):
    # Short paged requests can also use the unsplit 4096-key kernel.
    longest=min(limit,max(length for _,length in rows))
    parts=(longest+127)//128
    if longest<256 or (parts<=32 and len(rows)*h*parts*(d+3)>4*1024**2):
        return 1
    return parts


def _split(lib,src,read_args,merge_args,rows,parts,d,queries=1):
    # Reuse one <=16 MiB scratch allocation. A row is one query/head pair.
    step=min(rows,(4*1024**2)//(parts*(d+3)))
    step-=step%queries
    read=lib.query_tile if queries>1 else lib.batch_read
    tmp=torch.empty((step*parts,d+3),device=src[0].device,dtype=torch.float32)
    for first in range(0,rows,step):
        threads=min(step,rows-first)*128
        read(*src,tmp,parts,first,*read_args,threads=threads*parts//queries,group_size=128)
        lib.merge_intervals(tmp,*merge_args,parts,first,threads=threads,group_size=128)
    if rows>step:
        record('attention/tiled_scratch')


def _contig(x):
    return (isinstance(x,torch.Tensor) and x.layout==torch.strided and x.is_contiguous()
            and not x.is_neg() and not x.is_conj() and 0<x.numel()<2**31
            and x.storage_offset()+x.numel()<2**31)


def _tile(m,d,dv,bits):
    # Two masked rows do not usually amortize reading both visibility maps.
    if bits and m==2:
        return None
    return (m,d) if 2<=m<=4 and d in (64,96,128,192,256) and dv in (64,96,128) and bits in (0,8) else None


def _head_tile(group_size,d,dv,n,dtype):
    # For a single token, adjacent query heads within one KV group can
    # share the same key/value loads. Do not cross a group boundary.
    if d!=dv or d not in (64,96,128) or group_size<2:
        return None
    if dtype==torch.bfloat16:
        if n<2048 and d<128:
            return None
        limit=2 if n<2048 else 4
    else:
        limit=8 if n>=4096 else 4
    for count in (8,7,4,3,2):
        if count<=limit and group_size%count==0:
            return count,d
    if group_size==7 and d==64 and n>=4096:
        return 7,d
    return None


def _cache_view(x):
    """Expose a read-only storage span and element strides, including holes."""
    # A singleton feature has only offset zero. contiguous() can preserve
    # non-unit singleton strides on slices, including a one-element cache.
    if x.is_neg() or x.is_conj() or (x.size(3) != 1 and x.stride(3) != 1):
        return None
    strides=x.stride()[:3]
    if x.is_contiguous() and max(strides)<2**31:
        end=x.storage_offset()+x.numel()
        if end>=2**31:
            return None
        return x.as_strided((end,),(1,),0),strides
    strides=tuple(stride if count>1 else 0 for stride,count in zip(x.stride(),x.shape))
    # Include the initial storage offset. Bound every reachable Metal index,
    # not just the number of visible elements in a sliced or expanded view.
    end=x.storage_offset()+1+sum((count-1)*stride for count,stride in zip(x.shape,strides))
    if min(strides)<0 or not 0<end<2**31:
        return None
    return x.as_strided((end,),(1,),0),strides[:3]


def _choose_heads(q, k, v, mask, scale, keys, values, bits, strides, parts, count):
    """Vary heads sharing KV reads only. Keep each head's reduction unchanged."""
    from .autotune import mps_ready, select, torch_exact

    b, h, _, d = q.shape
    g, n = k.shape[1:3]
    if (
        not q.is_mps
        or count < 4
        or b * h * parts * (d + 3) > 4 * 1024**2
        or not mps_ready()
    ):
        return count
    choices = [count] + [r for r in (4, 3, 2) if r < count and (h // g) % r == 0]
    if len(choices) < 2:
        return count
    masks = () if mask is None else (mask,)
    from .spatial import _base

    src = (_base(q), keys[0], values[0])

    def run(r):
        lib = _library(q.dtype, bits, True, True, parts > 32, (r, d, d))
        out = torch.empty((b, h, 1, d), dtype=q.dtype, device=q.device)
        args = (
            *masks,
            k.storage_offset(),
            v.storage_offset(),
            h // r,
            g,
            d,
            n,
            float(scale),
            1,
            *strides,
            d,
            *keys[1],
            *values[1],
        )
        _split(lib, src, args, (out, d, n), b * h, parts, d, r)
        return out

    # Reuse decisions across growing caches, keeping short and wide merges apart.
    sig = (
        str(q.dtype),
        b,
        h,
        g,
        d,
        bits,
        (parts - 1).bit_length(),
        k.stride(2),
        v.stride(2),
        k.stride(3),
        v.stride(3),
    )
    return select(
        "gqa_heads",
        sig,
        {r: lambda r=r: run(r) for r in choices},
        torch.mps.synchronize,
        torch_exact,
    )


def _native_gqa_version(version):
    # Only stable releases. Older MPS builds failed real decode in issue #6.
    parts = version.split("+", 1)[0].split(".")
    return (len(parts) == 3 and all(p.isdecimal() for p in parts)
            and parts[0] == "2" and int(parts[1]) >= 11)


def _can_compare_gqa(q, k, v, mask, scale, parts):
    from .autotune import mps_ready

    b, h, m, d = q.shape
    n = k.size(2)
    return (
        q.is_mps and q.dtype in (torch.float16, torch.bfloat16)
        and _native_gqa_version(str(torch.__version__))
        and scale is None and d == v.size(3) and d in (64, 96, 128)
        and mask is not None and mask.dtype == torch.bool and mask.shape == (m, n)
        and all(t.is_contiguous() and not t.storage_offset() for t in (q, k, v, mask))
        # Bound expanded native K/V to 128 MiB and keep probes in one scratch tile.
        and b * h * n * d <= 32 * 1024**2
        and b * h * m * parts * (d + 3) <= 4 * 1024**2
        and mps_ready()
    )


def _compare_gqa(q, k, v, mask, tile, metal, native):
    from .autotune import select, torch_exact

    def run_native(query=q, key=k, value=v, visible=mask):
        return native(query, key, value, attn_mask=visible, enable_gqa=True)

    def confirm(_winner):
        # Degenerate inputs (e.g. zero values or an empty mask) can hide a
        # reduction difference. Check a second input without advancing user RNG.
        gen = torch.Generator(device="cpu").manual_seed(108)
        inputs = [torch.randn(t.shape, generator=gen, device="cpu").to(t)
                  for t in (q, k, v)]
        visible = torch.ones(mask.shape, dtype=torch.bool, device="cpu")
        visible[:, ::7] = False
        visible = visible.to(mask.device)
        return torch_exact(metal(*inputs, visible), run_native(*inputs, visible))

    signature = (str(q.dtype), *q.shape, k.size(1), k.size(2), tile)
    winner = select("gqa_backend", signature, {"metal": metal, "native": run_native},
                    torch.mps.synchronize, torch_exact, confirm=confirm)
    if winner == "native":
        record("attention/dense_gqa_native")
        return run_native()
    return None


def dense_decode(q,k,v,mask,scale,*,modifier=None,buffers=(),aux=False,native=None):
    """Read grouped KV directly, including padded and interleaved cache views."""
    from .spatial import _base
    if (q.layout!=torch.strided or q.is_conj() or q.is_neg() or k.shape[:3]!=v.shape[:3]
            or q.shape[0]!=k.shape[0] or q.shape[3]!=k.shape[3]
            or k.layout!=torch.strided or v.layout!=torch.strided):
        return None
    b,h,m,d=q.shape
    g,n=k.shape[1:3]
    dv=v.size(3)
    within = (1<=m<=8 and 1024<=n<=32768) if modifier is None else (1<=m<=32768 and 1<=n<=32768)
    limit=1024 if modifier is not None else 256
    if not (b>0 and 0<g<=h and h%g==0 and within and 0<d<=limit and 0<dv<=limit):
        return None
    keys,values=_cache_view(k),_cache_view(v)
    if keys is None or values is None:
        return None
    rows=b*h*m
    strides=(0,0,0)
    if mask is not None:
        if (mask.layout!=torch.strided or mask.device!=q.device or mask.dtype not in (torch.bool,torch.float32,q.dtype)
                or not 2<=mask.ndim<=4 or mask.size(-1)!=n or mask.numel()>=2**31
                or mask.is_neg() or mask.is_conj()):
            return None
        shape=(1,)*(4-mask.ndim)+tuple(mask.shape)
        if any(x not in (1,y) for x,y in zip(shape,(b,h,m,n))):
            return None
    compare = (native is not None and modifier is None and not aux and not buffers
               and _can_compare_gqa(q, k, v, mask, scale, (n+127)//128))
    original_mask = mask
    scale=d**-.5 if scale is None else scale
    if type(scale) not in (int,float) or not -3.4e38<=scale<=3.4e38:
        return None
    parts=(n+127)//128
    if rows*max(d,dv,128)>=2**31:
        return None
    if mask is not None:
        # Retain broadcasts rather than allocating B*H*Q*N bytes. Collapse
        # expanded leading dimensions before making the mask contiguous.
        while mask.ndim<4:
            mask=mask.unsqueeze(0)
        mask=_base(mask[tuple(slice(1) if s==0 else slice(None) for s in mask.stride()[:3])])
        strides=tuple(0 if mask.size(i)==1 else mask.stride(i) for i in range(3))
    bits=0 if mask is None else 8 if mask.dtype==torch.bool else 32
    if bits==32:
        mask=mask.float()
    tile=_tile(m,d,dv,bits) if modifier is None else None
    effective_heads=h
    # A shared boolean mask is identical across all heads in the tile.
    if modifier is None and m==1 and bits in (0,8) and strides[1]==0:
        tile=_head_tile(h//g,d,dv,n,q.dtype)
        if tile:
            if not aux and not buffers:
                count = _choose_heads(q,k,v,mask,scale,keys,values,bits,strides,parts,tile[0])
                tile = (count,d)
            effective_heads=h//tile[0]
    if tile:
        tile=(*tile,dv)
    # With a single interval the numerator and denominator are already
    # final. Write them directly unless the caller also needs score stats.
    direct=parts==1 and not aux and tile is None
    lib=_library(q.dtype,bits,not direct,True,parts>32,tile,modifier,aux)
    masks=() if mask is None else (mask,)
    args=(*masks,k.storage_offset(),v.storage_offset(),effective_heads,g,dv,n,float(scale),m,*strides,d,
          *keys[1],*values[1])
    if compare:
        def metal(query=q, key=k, value=v, visible=original_mask):
            result = torch.empty((b,h,m,dv),dtype=q.dtype,device=q.device)
            _split(lib, (query,key,value), (visible,*args[1:]), (result,dv,n),
                   rows, parts, dv, tile[0] if tile else 1)
            return result

        selected = _compare_gqa(q,k,v,original_mask,tile,metal,native)
        if selected is not None:
            return selected
    if effective_heads != h:
        record('attention/shared_kv_heads')
    out=torch.empty((b,h,m,dv),dtype=q.dtype,device=q.device)
    stats=torch.empty((b,h,m,3 if aux==2 else 2),dtype=torch.float32,device=q.device) if aux else None
    merge=(out,stats,dv,n) if aux else (out,dv,n)
    src=(_base(q),keys[0],values[0])
    if direct:
        lib.batch_read(*src,out,*args,*buffers,threads=rows*128,group_size=128)
        record('attention/single_interval')
    else:
        _split(lib,src,args+buffers,merge,rows,parts,dv,tile[0] if tile else 1)
    if tile:
        record("attention/query_tile")
    if dv!=d:
        record('attention/asymmetric_width')
    if not (k.is_contiguous() or k.transpose(1,2).is_contiguous()) or not (
            v.is_contiguous() or v.transpose(1,2).is_contiguous()):
        record('attention/strided_cache')
    if k.is_contiguous()!=v.is_contiguous():
        record('attention/mixed_layout')
    if bits==32:
        record('attention/additive_mask')
    if parts>32:
        record('attention/long_gqa')
    record('attention/dense_gqa_metal')
    return (out,stats) if aux else out


def _requests(indptr,indices,last,size,window,maximum=4096):
    if not all(_contig(x) and x.ndim==1 and x.dtype==torch.int32 and x.device.type in ('cpu','mps')
               for x in (indptr,indices,last)):
        raise Unsupported("Expected three contiguous int32 page metadata vectors")
    if len(indptr)!=len(last)+1 or len(last)>65536:
        raise Unsupported("Expected one nonempty page interval per request")
    boundaries,pages,tails=(x.tolist() for x in (indptr,indices,last))
    if boundaries[0]!=0 or boundaries[-1]!=len(pages) or min(pages)<0:
        raise Unsupported("Invalid page index or interval endpoints")
    rows=[]
    for start,end,n in zip(boundaries,boundaries[1:],tails):
        length=(end-start-1)*size+n
        if (not 0<=start<end<=len(pages) or not 1<=n<=size or length>=2**31
                or min(length,window)>maximum):
            raise Unsupported(f"Expected populated pages and at most {maximum} visible keys per request")
        rows.append((start,length))
    return rows,pages


def _dtype(value):
    for dtype in (torch.float16,torch.bfloat16,torch.float32):
        if value is dtype or type(value) is str and value==str(dtype).split('.')[-1]:
            return dtype
    raise Unsupported("Expected unquantized real head arrays")


def _query_rows(ptr,rows,causal):
    if (not _contig(ptr) or ptr.ndim!=1 or ptr.dtype!=torch.int32
            or ptr.device.type not in ('cpu','mps') or len(ptr)!=len(rows)+1):
        raise Unsupported("Expected one contiguous int32 query interval per request")
    edges=ptr.tolist()
    if edges[0]!=0 or not 0<edges[-1]<=65536 or any(a>=b for a,b in zip(edges,edges[1:])):
        raise Unsupported("Expected nonempty query intervals with at most 65536 tokens in total")
    expanded=[]
    for (start,length),a,b in zip(rows,edges,edges[1:]):
        count=b-a
        if causal:
            if count>length:
                raise Unsupported("A causal query suffix cannot exceed its key sequence")
            # Each query reads a prefix ending at its own position. The shader
            # applies the left window to this prefix, including on shared pages.
            expanded.extend((start,end) for end in range(length-count+1,length+1))
        else:
            expanded.extend([(start,length)]*count)
    return expanded


def _mask_rows(rows,requests,custom,packed,device,segmented=False):
    # Boolean masks concatenate all request matrices without row padding.
    # Only explicit batch-invariant prefill specifies per-request padding.
    bits=1 if packed is not None else 8
    mask=packed if bits==1 else custom
    if (bits==1 and requests!=1 and not segmented or not _contig(mask) or mask.ndim!=1
            or mask.device.type not in ('cpu','mps')
            or mask.dtype!=(torch.uint8 if bits==1 else torch.bool)):
        raise Unsupported("Expected a flat boolean mask or a supported little-endian packed layout")
    offsets=[]
    total=0
    previous=None
    for start,length in rows:
        # Every nonempty request has a distinct page-table start, even
        # when two requests refer to the same physical prefix pages.
        if bits==1 and segmented and start!=previous:
            total=(total+7)//8*8
            previous=start
        offsets.append((start,length,total))
        total+=length
    if total>=2**31 or len(mask)!=(total*bits+7)//8:
        raise Unsupported("Mask length disagrees with the query and key intervals")
    return offsets,bits,mask.to(device=device,dtype=torch.uint8,copy=True)


class _Paged:
    def __init__(self,float_workspace_buffer,kv_layout='NHD',use_cuda_graph=False,use_tensor_cores=False,
                 *,backend='auto',**options):
        w=float_workspace_buffer
        if (options or not _contig(w) or not w.is_mps or w.ndim!=1 or w.dtype not in (torch.uint8,torch.float32)
                or kv_layout not in ('NHD','HND') or use_cuda_graph is not False
                or use_tensor_cores is not False or backend!='auto'):
            raise Unsupported("Expected an MPS workspace and automatic dense paged attention")
        self._workspace=w
        self._layout=kv_layout
        self._plan=None

    def _build(self,indptr,indices,last_page_len,h,g,d,size,args,options,queries=None,causal=False,
               custom=None,packed=None):
        self._plan=None
        position=options.pop('pos_encoding_mode','NONE')
        window=options.pop('window_left',-1)
        cap=options.pop('logits_soft_cap',None)
        scale=options.pop('sm_scale',None)
        common=options.pop('data_type',None)
        qtype=options.pop('q_data_type',None)
        ktype=options.pop('kv_data_type',None)
        otype=options.pop('o_data_type',None)
        if (args or options or position!='NONE' or common is not None and (qtype is not None or ktype is not None)
                or any(type(v) is not int or not 0<v<2**31 for v in (h,g,d,size))
                or h%g or d>256 or size>1024 or type(window) is not int or not -1<=window<2**31-1):
            raise Unsupported("Invalid paged attention plan or unsupported option")
        dtype=_dtype(common if common is not None else torch.float16 if qtype is None else qtype)
        cap=0. if cap is None else cap
        scale=d**-.5 if scale is None else scale
        if (any(v is not None and _dtype(v)!=dtype for v in (ktype,otype))
                or any(type(v) not in (int,float) or not math.isfinite(v) or abs(v)>3.4e38 for v in (scale,cap))
                or cap<0 or 0<cap<1e-37):
            raise Unsupported("Expected matched head types and finite FP32 scaling")
        maximum=32768 if queries is None else 4096
        limit=maximum+1 if window<0 else window+1
        rows,pages=_requests(indptr,indices,last_page_len,size,limit,maximum)
        bits,mask=0,None
        if queries is not None:
            masked=custom is not None or packed is not None
            if (masked or not causal) and window!=-1:
                raise Unsupported("Left windows require causal prefill without a custom mask")
            if self._invariant and (not masked or dtype!=torch.bfloat16 or cap!=0.):
                raise Unsupported("Batch-invariant prefill requires an explicit mask, BF16 and no soft cap")
            requests=len(rows)
            rows=_query_rows(queries,rows,causal and not masked)
            if masked:
                rows,bits,mask=_mask_rows(rows,requests,custom,packed,self._workspace.device,self._invariant)
        if len(rows)*h*max(d,128)>=2**31:
            raise Unsupported("Paged attention grid exceeds address bounds")
        def snapshot(data):
            return torch.tensor(data,dtype=torch.int32,device=self._workspace.device)
        parts=_intervals(rows,h,d,limit) if queries is None else 1
        self._plan=(h,g,d,size,dtype,window,float(scale),float(cap),max(pages),
                    snapshot(rows),snapshot(pages),bits,mask,parts)
        record(self._plan_event)

    def run(self,q,paged_kv_cache,*args,out=None,lse=None,return_lse=False,window_left=None,**options):
        if (not self._plan or args or options or type(return_lse) is not bool
                or lse is not None and not return_lse):
            raise Unsupported("Expected a valid paged attention plan and no unsupported run options")
        h,g,d,size,dtype,window,scale,cap,last,rows,pages,bits,mask,parts=self._plan
        b=len(rows)
        device=self._workspace.device
        if (not _contig(q) or q.device!=device or q.dtype!=dtype or q.shape!=(b,h,d)
                or window_left is not None and (type(window_left) is not int or window_left!=window)):
            raise Unsupported("Query or window disagrees with the plan")
        check_inference('flashinfer.batch',q)
        cache=paged_kv_cache
        hnd=self._layout=='HND'
        tail=(g,size,d) if hnd else (size,g,d)
        if isinstance(cache,tuple) and len(cache)==2:
            k,v=cache
            planes=1
            if (not _contig(k) or not _contig(v) or k.shape!=v.shape or k.ndim!=4
                    or k.shape[1:]!=tail or k.dtype!=dtype or v.dtype!=dtype
                    or k.device!=device or v.device!=device):
                raise Unsupported("Expected separate contiguous key and value pages")
            vo=v.storage_offset()
        else:
            k=v=cache
            planes=2
            if (not _contig(cache) or cache.ndim!=5 or cache.shape[1:]!=(2,*tail)
                    or cache.dtype!=dtype or cache.device!=device):
                raise Unsupported("Expected contiguous packed key and value pages")
            vo=cache.storage_offset()+size*g*d
        if last>=len(k):
            raise Unsupported("Physical page is outside the supplied cache")
        seen={t.untyped_storage().data_ptr() for t in (self._workspace,q,k,v,rows,pages)}
        if bits:
            seen.add(mask.untyped_storage().data_ptr())
        for dst,shape,kind in ((out,(b,h,d),dtype),(lse,(b,h),torch.float32)):
            if dst is not None:
                if (not _contig(dst) or dst.device!=device or dst.shape!=shape or dst.dtype!=kind
                        or dst.untyped_storage().data_ptr() in seen):
                    raise Unsupported("Expected independent contiguous result buffers")
                seen.add(dst.untyped_storage().data_ptr())
        def storage(x):
            return x.as_strided((x.numel()+x.storage_offset(),),(1,),0)
        result=torch.empty((b,h,d),device=device,dtype=dtype) if out is None or out.storage_offset() else out
        state=torch.empty((b,h),device=device,dtype=torch.float32) if lse is None or lse.storage_offset() else lse
        from .spatial import _base
        masks=(mask,) if bits else ()
        visible=32768 if window<0 else min(32768,window+1)
        src=(_base(q),storage(k),storage(v))
        args=(pages,rows,*masks,k.storage_offset(),vo,planes,h,g,d,size,int(hnd),visible,scale,cap)
        if parts>1:
            lib=_library(dtype,0,True,wide=parts>32)
            _split(lib,src,args,(result,state,rows,h,d,visible),b*h,parts,d)
            if parts>32:
                record('flashinfer/long_decode')
            record('flashinfer/split_decode')
        else:
            _kernel(dtype,bits)(*src,result,state,*args,threads=b*h*128,group_size=128)
        if out is not None and result is not out:
            result=out.copy_(result)
        if lse is not None and state is not lse:
            state=lse.copy_(state)
        if bits:
            record('flashinfer/paged_packed_mask' if bits==1 else 'flashinfer/paged_bool_mask')
        record(self._run_event)
        return (result,state) if return_lse else result

    def run_return_lse(self,*args,**kwargs):
        return self.run(*args,return_lse=True,**kwargs)


class BatchDecodeWithPagedKVCacheWrapper(_Paged):
    _plan_event='flashinfer/batch_plan'
    _run_event='flashinfer/batch_decode_metal'

    def plan(self,indptr,indices,last_page_len,num_qo_heads,num_kv_heads,head_dim,page_size,
             *args,**options):
        self._build(indptr,indices,last_page_len,num_qo_heads,num_kv_heads,head_dim,page_size,args,options)


class BatchPrefillWithPagedKVCacheWrapper(_Paged):
    _plan_event='flashinfer/paged_prefill_plan'
    _run_event='flashinfer/paged_prefill_metal'

    def __init__(self,float_workspace_buffer,kv_layout='NHD',use_cuda_graph=False,*,backend='auto',
                 batch_invariant=False,**options):
        self._invariant=batch_invariant
        if options or type(batch_invariant) is not bool:
            raise Unsupported("Unsupported paged prefill workspace options")
        super().__init__(float_workspace_buffer,kv_layout,use_cuda_graph,backend=backend)

    def plan(self,qo_indptr,paged_kv_indptr,paged_kv_indices,paged_kv_last_page_len,
             num_qo_heads,num_kv_heads,head_dim_qk,page_size,head_dim_vo=None,custom_mask=None,
             packed_custom_mask=None,causal=False,pos_encoding_mode='NONE',use_fp16_qk_reduction=False,
             sm_scale=None,window_left=-1,logits_soft_cap=None,*,q_data_type='float16',
             kv_data_type=None,o_data_type=None,**options):
        self._plan=None
        if (options or qo_indptr is None or type(causal) is not bool
                or use_fp16_qk_reduction is not False
                or head_dim_vo is not None and (type(head_dim_vo) is not int or head_dim_vo!=head_dim_qk)):
            raise Unsupported("Expected dense paged prefill with matching key and value widths")
        settings=dict(pos_encoding_mode=pos_encoding_mode,sm_scale=sm_scale,window_left=window_left,
                      logits_soft_cap=logits_soft_cap,q_data_type=q_data_type,
                      kv_data_type=kv_data_type,o_data_type=o_data_type)
        self._build(paged_kv_indptr,paged_kv_indices,paged_kv_last_page_len,num_qo_heads,
                    num_kv_heads,head_dim_qk,page_size,(),settings,qo_indptr,causal,custom_mask,packed_custom_mask)
