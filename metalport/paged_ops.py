"""Checked dense paged-cache operations for local PyTorch inference."""
import math
from functools import lru_cache
from pathlib import Path
import torch
from .runtime import Unsupported, check_inference, record
from .spatial import _base


@lru_cache(maxsize=3)
def _library(dtype):
    typ={torch.float32:'float',torch.float16:'half',torch.bfloat16:'bfloat'}[dtype]
    return torch.mps.compile_shader(f'#define T {typ}\n'+Path(__file__).with_suffix('.metal').read_text())


def _storage(t):
    # Bind the cache at storage offset zero. The shader applies the validated
    # element offset, including when K and V share two slices of one allocation.
    return t.as_strided((t.storage_offset()+t.numel(),),(1,),0)


def _fused(k,v):
    return k.is_mps and all(t.storage_offset()+t.numel()<2**31 for t in (k,v))


def _tensor(t,device,dtype,rank):
    return (isinstance(t,torch.Tensor) and t.device==device and t.dtype==dtype
            and t.layout==torch.strided and not t.is_neg() and t.ndim==rank
            and 0<t.numel()<2**31 and t.is_contiguous())


def _check(x,kind,k_scale,v_scale):
    if (not isinstance(x,torch.Tensor) or x.device.type not in ('cpu','mps')
            or x.dtype not in (torch.float32,torch.float16,torch.bfloat16)
            or not _tensor(x,x.device,x.dtype,3)):
        raise Unsupported("Expected contiguous token, head and channel axes")
    check_inference('paged_cache',x)
    if (kind!='auto' or not all(isinstance(s,torch.Tensor) and s.numel()==1
            and s.device==x.device and s.dtype==torch.float32 and s.layout==torch.strided
            for s in (k_scale,v_scale))):
        raise Unsupported("Expected unquantized auto cache with scalar FP32 scale arguments")


def _overlap(a,b):
    if a.untyped_storage().data_ptr()!=b.untyped_storage().data_ptr():
        return False
    left=a.storage_offset()*a.element_size()
    right=b.storage_offset()*b.element_size()
    return left < right+b.numel()*b.element_size() and right < left+a.numel()*a.element_size()


def _layout(k,v,x,h,flash):
    d=x.size(-1)
    pack=16//x.element_size()
    if (not _tensor(k,x.device,x.dtype,4 if flash else 5) or not _tensor(v,x.device,x.dtype,4)
            or d%pack or _overlap(k,v)):
        raise Unsupported("Expected disjoint contiguous K and V cache ranges")
    blocks=k.size(0)
    width=k.size(1 if flash else 3)
    if flash:
        match=k.shape==v.shape==(blocks,width,h,d)
    else:
        match=k.shape==(blocks,h,d//pack,width,pack) and v.shape==(blocks,h,d,width)
    if not match or width not in (8,16,32):
        raise Unsupported("Unsupported cache layout or page width")
    return blocks,width,pack


def _write(key,value,k,v,slots,kind,ks,vs,flash):
    _check(key,kind,ks,vs)
    n,h,d=key.shape
    blocks,width,pack=_layout(k,v,key,h,flash)
    if (not _tensor(value,key.device,key.dtype,3) or value.shape!=key.shape
            or not _tensor(slots,key.device,torch.int64,1) or len(slots)>n
            or any(_overlap(dst,src) for dst in (k,v) for src in (key,value,slots,ks,vs))):
        raise Unsupported("Incompatible cache inputs, mapping or aliases")
    mapping=slots.tolist()
    live=[s for s in mapping if s>=0]
    if (any(s < -1 or s>=blocks*width for s in mapping) or len(set(live))!=len(live)):
        raise Unsupported("Cache writes require unique in-range slots or -1 padding")
    if live and _fused(k,v):
        _library(k.dtype).scatter_pages(_storage(k),_storage(v),_base(key),_base(value),
                _base(slots),k.storage_offset(),v.storage_offset(),h,d,width,int(flash),
                threads=len(mapping)*h*d)
        record('paged_cache/scatter_metal')
    elif live:
        indices=torch.tensor(live,device=key.device,dtype=torch.long)
        if len(live)==len(mapping):
            key,value=key[:len(live)],value[:len(live)]
        else:
            rows=torch.tensor([i for i,s in enumerate(mapping) if s>=0],device=key.device,dtype=torch.long)
            key,value=key.index_select(0,rows),value.index_select(0,rows)
        if flash:
            k.view(-1,h,d).index_copy_(0,indices,key)
            v.view(-1,h,d).index_copy_(0,indices,value)
        else:
            pages,offsets=indices//width,indices%width
            k[pages,:,:,offsets,:]=key.reshape(-1,h,d//pack,pack)
            v[pages,:,:,offsets]=value
    record('paged_cache/write_flash' if flash else 'paged_cache/write')


def reshape_and_cache(key,value,key_cache,value_cache,slot_mapping,kv_cache_dtype,k_scale,v_scale):
    _write(key,value,key_cache,value_cache,slot_mapping,kv_cache_dtype,k_scale,v_scale,False)


def reshape_and_cache_flash(key,value,key_cache,value_cache,slot_mapping,kv_cache_dtype,k_scale,v_scale):
    _write(key,value,key_cache,value_cache,slot_mapping,kv_cache_dtype,k_scale,v_scale,True)


def paged_attention_v1(out,query,key_cache,value_cache,num_kv_heads,scale,block_tables,seq_lens,
                       block_size,max_seq_len,alibi_slopes,kv_cache_dtype,k_scale,v_scale,
                       tp_rank=0,blocksparse_local_blocks=0,blocksparse_vert_stride=0,
                       blocksparse_block_size=64,blocksparse_head_sliding_step=0):
    return _decode(out,query,key_cache,value_cache,num_kv_heads,scale,block_tables,seq_lens,
                   block_size,max_seq_len,alibi_slopes,kv_cache_dtype,k_scale,v_scale,tp_rank,
                   blocksparse_local_blocks,blocksparse_vert_stride,blocksparse_block_size,
                   blocksparse_head_sliding_step,None)


def paged_attention_v2(out,exp_sum,max_logits,tmp_out,query,key_cache,value_cache,num_kv_heads,scale,block_tables,seq_lens,
                       block_size,max_seq_len,alibi_slopes,kv_cache_dtype,k_scale,v_scale,
                       tp_rank=0,blocksparse_local_blocks=0,blocksparse_vert_stride=0,
                       blocksparse_block_size=64,blocksparse_head_sliding_step=0):
    return _decode(out,query,key_cache,value_cache,num_kv_heads,scale,block_tables,seq_lens,
                   block_size,max_seq_len,alibi_slopes,kv_cache_dtype,k_scale,v_scale,tp_rank,
                   blocksparse_local_blocks,blocksparse_vert_stride,blocksparse_block_size,
                   blocksparse_head_sliding_step,(exp_sum,max_logits,tmp_out))


def _decode(out,query,key_cache,value_cache,num_kv_heads,scale,block_tables,seq_lens,
                       block_size,max_seq_len,alibi_slopes,kv_cache_dtype,k_scale,v_scale,
                       tp_rank,blocksparse_local_blocks,blocksparse_vert_stride,
                       blocksparse_block_size,blocksparse_head_sliding_step,scratch):
    _check(query,kv_cache_dtype,k_scale,v_scale)
    options=(tp_rank,blocksparse_local_blocks,blocksparse_vert_stride,blocksparse_block_size,
             blocksparse_head_sliding_step)
    n,heads,d=query.shape
    h=num_kv_heads
    if (not all(type(v) is int for v in (*options,h,block_size,max_seq_len))
            or options!=(0,0,0,64,0) or h<=0 or heads%h or d not in (32,64,80,96,112,128,192,256)
            or type(scale) is not float or not math.isfinite(scale) or abs(scale)>3.4e38):
        raise Unsupported("Expected dense single-rank grouped attention and a finite scale")
    blocks,width,pack=_layout(key_cache,value_cache,query,h,False)
    dev=query.device
    if (not _tensor(out,dev,query.dtype,3) or out.shape!=query.shape
            or not _tensor(block_tables,dev,torch.int32,2) or block_tables.size(0)!=n
            or not _tensor(seq_lens,dev,torch.int32,1) or seq_lens.numel()!=n
            or block_size!=width or not 0<max_seq_len<2**31
            or (alibi_slopes is not None and (not _tensor(alibi_slopes,dev,torch.float32,1)
                or alibi_slopes.numel()!=heads or not alibi_slopes.isfinite().all()))
            or any(_overlap(out,t) for t in (query,key_cache,value_cache,block_tables,
                   seq_lens,k_scale,v_scale,alibi_slopes) if t is not None)):
        raise Unsupported("Invalid cache metadata, output or slopes")
    # Validate a single device snapshot before either pass can mutate storage.
    if dev.type=='mps' and block_tables.numel()+n<=2**20:
        metadata=torch.cat((seq_lens[:,None],block_tables),dim=1).tolist()
        lengths=[row[0] for row in metadata]
        tables=(row[1:] for row in metadata)
    else:
        lengths=seq_lens.tolist()
        tables=block_tables.tolist()
    for size,row in zip(lengths,tables):
        count=(size+width-1)//width
        if (not 0<size<=max_seq_len or count>len(row)
                or any(i<0 or i>=blocks for i in row[:count])
                or len(set(row[:count]))!=count or size*heads>=2**31):
            raise Unsupported("Missing or invalid active cache pages")
    parts=0
    # In the single-pass variant the statistic slots are never accessed.
    sums,peaks,tmp=k_scale,v_scale,out
    if scratch is not None:
        sums,peaks,tmp=scratch
        parts=(max_seq_len+511)//512
        shape=(n,heads,parts)
        if (width not in (8,16,32) or not _tensor(tmp,dev,query.dtype,4)
                or tmp.shape!=(*shape,d) or any(not _tensor(t,dev,torch.float32,3) or t.shape!=shape
                                                for t in (sums,peaks))):
            raise Unsupported("Expected one v2 scratch slot per 512 positions and query head")
        buffers=[query,key_cache,value_cache,block_tables,seq_lens,k_scale,v_scale,alibi_slopes,out]
        regions={}
        for t in buffers:
            if t is not None:
                regions.setdefault(t.untyped_storage().data_ptr(),[]).append(t)
        for dest in scratch:
            shared=regions.setdefault(dest.untyped_storage().data_ptr(),[])
            if any(_overlap(dest,t) for t in shared):
                raise Unsupported("Attention scratch storage must be disjoint")
            shared.append(dest)
    if (_fused(key_cache,value_cache) and (parts or max(lengths)<=2048) and not out.storage_offset()
            and (not parts or not any(t.storage_offset() for t in scratch))
            and n*heads*max(1,parts)*128<2**31):
        lib=_library(query.dtype)
        lib.decode_pages(tmp,_base(query),_storage(key_cache),_storage(value_cache),
                _base(block_tables),_base(seq_lens),_base(alibi_slopes if alibi_slopes is not None else k_scale),
                key_cache.storage_offset(),value_cache.storage_offset(),heads,h,d,width,block_tables.size(1),
                int(alibi_slopes is not None),scale,parts,sums,peaks,out,
                threads=n*heads*max(parts,1)*128,group_size=128)
        if parts:
            if parts>1:
                lib.merge_pages(out,tmp,sums,peaks,_base(seq_lens),heads,d,parts,
                                threads=n*heads*128,group_size=128)
            else:
                record('paged_cache/single_partition')
            record('paged_cache/partition_metal')
        else:
            record('paged_cache/decode_metal')
        record('paged_cache/attention_v2' if parts else 'paged_cache/attention_v1')
        return
    answers=[]
    # Gather only active pages for one sequence, sharing KV heads across query groups.
    for i,size in enumerate(lengths):
        ids=block_tables[i,:(size+width-1)//width].long()
        k=key_cache.index_select(0,ids).permute(1,0,3,2,4).reshape(h,-1,d)[:,:size]
        v=value_cache.index_select(0,ids).permute(1,0,3,2).reshape(h,-1,d)[:,:size]
        q=query[i].view(h,heads//h,d).float()
        score=torch.bmm(q,k.float().transpose(1,2))*scale
        if alibi_slopes is not None:
            positions=torch.arange(1-size,1,device=dev,dtype=torch.float32)
            score=score+alibi_slopes.view(h,-1,1)*positions
        if parts:
            count=(size+511)//512
            for j,chunk in enumerate(score.split(512,-1)):
                peak=chunk.amax(-1,keepdim=True)
                p=(chunk-peak).exp()
                total=p.sum(-1,keepdim=True)
                p=(p/(total+1e-6)).to(query.dtype).float()
                val=v[:,j*512:(j+1)*512].float()
                tmp[i,:,j].copy_(torch.bmm(p,val).reshape(heads,d))
                sums[i,:,j].copy_(total.reshape(heads))
                peaks[i,:,j].copy_(peak.reshape(heads))
            if count==1:
                answers.append(tmp[i,:,0])
            else:
                m=peaks[i,:,:count]
                weights=sums[i,:,:count]*(m-m.amax(-1,keepdim=True)).exp()
                weights=weights/(weights.sum(-1,keepdim=True)+1e-6)
                answers.append((tmp[i,:,:count].float()*weights.unsqueeze(-1)).sum(1))
            continue
        p=(score-score.amax(-1,keepdim=True)).exp()
        p=p/(p.sum(-1,keepdim=True)+1e-6)
        answers.append(torch.bmm(p.to(query.dtype).float(),v.float()).reshape(heads,d))
    out.copy_(torch.stack(answers).to(query.dtype))
    record('paged_cache/attention_v2' if parts else 'paged_cache/attention_v1')
