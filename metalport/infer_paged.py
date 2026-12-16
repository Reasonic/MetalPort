"""Read-only, planned FlashInfer-style batched decode and prefill on MPS."""
from functools import lru_cache
import math
from pathlib import Path

import torch
from .runtime import Unsupported,check_inference,record


@lru_cache(maxsize=3)
def _kernel(dtype):
    t={torch.float32:'float',torch.float16:'half',torch.bfloat16:'bfloat'}[dtype]
    return torch.mps.compile_shader('#define T '+t+'\n'+Path(__file__).with_suffix('.metal').read_text()).batch_read


def _contig(x):
    return (isinstance(x,torch.Tensor) and x.layout==torch.strided and x.is_contiguous()
            and not x.is_neg() and not x.is_conj() and 0<x.numel()<2**31
            and x.storage_offset()+x.numel()<2**31)


def _requests(indptr,indices,last,size,window):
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
                or min(length,window)>4096):
            raise Unsupported("Expected populated pages and at most 4096 visible keys per request")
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

    def _build(self,indptr,indices,last_page_len,h,g,d,size,args,options,queries=None,causal=False):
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
        limit=4097 if window<0 else window+1
        rows,pages=_requests(indptr,indices,last_page_len,size,limit)
        if queries is not None:
            if not causal and window!=-1:
                raise Unsupported("Left windows require causal prefill")
            rows=_query_rows(queries,rows,causal)
        if len(rows)*h*max(d,128)>=2**31:
            raise Unsupported("Paged attention grid exceeds address bounds")
        def snapshot(data):
            return torch.tensor(data,dtype=torch.int32,device=self._workspace.device)
        self._plan=(h,g,d,size,dtype,window,float(scale),float(cap),max(pages),snapshot(rows),snapshot(pages))
        record(self._plan_event)

    def run(self,q,paged_kv_cache,*args,out=None,lse=None,return_lse=False,window_left=None,**options):
        if (not self._plan or args or options or type(return_lse) is not bool
                or lse is not None and not return_lse):
            raise Unsupported("Expected a valid paged attention plan and no unsupported run options")
        h,g,d,size,dtype,window,scale,cap,last,rows,pages=self._plan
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
        _kernel(dtype)(_base(q),storage(k),storage(v),result,state,pages,rows,
                       k.storage_offset(),vo,planes,h,g,d,size,int(hnd),4097 if window<0 else min(4097,window+1),
                       scale,cap,threads=b*h*128,group_size=128)
        if out is not None and result is not out:
            result=out.copy_(result)
        if lse is not None and state is not lse:
            state=lse.copy_(state)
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

    def __init__(self,float_workspace_buffer,kv_layout='NHD',use_cuda_graph=False,*,backend='auto',**options):
        if options:
            raise Unsupported("Unsupported paged prefill workspace options")
        super().__init__(float_workspace_buffer,kv_layout,use_cuda_graph,backend=backend)

    def plan(self,qo_indptr,paged_kv_indptr,paged_kv_indices,paged_kv_last_page_len,
             num_qo_heads,num_kv_heads,head_dim_qk,page_size,head_dim_vo=None,custom_mask=None,
             packed_custom_mask=None,causal=False,pos_encoding_mode='NONE',use_fp16_qk_reduction=False,
             sm_scale=None,window_left=-1,logits_soft_cap=None,*,q_data_type='float16',
             kv_data_type=None,o_data_type=None,**options):
        self._plan=None
        if (options or qo_indptr is None or type(causal) is not bool or custom_mask is not None
                or packed_custom_mask is not None or use_fp16_qk_reduction is not False
                or head_dim_vo is not None and (type(head_dim_vo) is not int or head_dim_vo!=head_dim_qk)):
            raise Unsupported("Expected dense paged prefill with matching key and value widths")
        settings=dict(pos_encoding_mode=pos_encoding_mode,sm_scale=sm_scale,window_left=window_left,
                      logits_soft_cap=logits_soft_cap,q_data_type=q_data_type,
                      kv_data_type=kv_data_type,o_data_type=o_data_type)
        self._build(paged_kv_indptr,paged_kv_indices,paged_kv_last_page_len,num_qo_heads,
                    num_kv_heads,head_dim_qk,page_size,(),settings,qo_indptr,causal)
