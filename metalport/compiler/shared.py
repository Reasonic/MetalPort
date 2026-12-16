"""State-machine synchronization for statically allocated CUDA shared storage."""
import re

from .ir import require


def regions(fn, ops):
    table={}
    for field in fn.module.global_variables:
        match=re.fullmatch(r'\[(\d+) x (float|i32)\]',str(field.global_value_type))
        if match and str(field.type)=='ptr addrspace(3)' and (
                ' undef' in str(field) or match[1]=='0' and 'external ' in str(field)):
            table[field.name]=(int(match[1]),match[2])
    result={}
    for inst in ops:
        for v in inst.operands:
            if v.value_kind.name!='constant_expr':
                continue
            key=re.fullmatch(r'ptr addrspacecast \(ptr addrspace\(3\) @([a-zA-Z0-9_.$]+) to ptr\)',str(v))
            if key and key[1] in table:
                result[v]=table[key[1]]
    require(sum(n==0 for n,_ in result.values())<=1,'Multiple dynamic shared aliases')
    require(sum(n for n,_ in result.values())<=3583,'Shared-memory tracking exceeds 28 KiB')
    return result


def access(slot,idx,value,dtype,write,capacity):
    # stamp 0 means uninitialized. For each phase, reads publish 2*p and
    # stores 2*p+1. Atomic storage avoids races even on a rejected program.
    offset=f'uint({idx})'
    bound=f'{capacity}ul' if capacity else 'MP_SHARED_SIZE'
    code=[f'if(ulong({idx})>={bound})'+'{fail(1u); return;}','{']
    tag='2u*phase+1u' if write else '2u*phase'
    code.append(f'uint prior=atomic_fetch_max_explicit(&stamp{slot}[{offset}],{tag},memory_order_relaxed);')
    if write:
        code+=['if(prior>=2u*phase){fail(16u);return;}',
               f'atomic_store_explicit(&cell{slot}[{offset}],as_type<uint>({value}),memory_order_relaxed);']
    else:
        code+=['if(!prior || prior==2u*phase+1u){fail(16u);return;}',
               f'{value}=as_type<{dtype}>(atomic_load_explicit(&cell{slot}[{offset}],memory_order_relaxed));']
    return code+['}']


def execution(body, slots):
    # A lane yields a continuation ID, completion, or failure. All lanes
    # rendezvous outside the divergent CFG, even when one has failed.
    prefix=['threadgroup uint arrival[1024];','threadgroup uint resume;',
            'uint linear=lane.x+size.x*(lane.y+size.y*lane.z);',
            'uint count=size.x*size.y*size.z;']
    for slot,(n,_) in slots.items():
        n=n or 'MP_SHARED_SIZE'
        prefix += [f'threadgroup atomic_uint cell{slot}[{n}],stamp{slot}[{n}];',
                   f'for(uint t=linear;t<{n};t+=count) atomic_store_explicit(&stamp{slot}[t],0u,memory_order_relaxed);']
    return prefix+['''threadgroup_barrier(mem_flags::mem_threadgroup);
    uint pc=0, budget=16384;
    for(uint phase=1;phase<=1024;phase++){
        uint next=0;
        while(budget>0){
            --budget;
            switch(pc){''',
        *(line.replace('return;', 'break;') for line in body),
        '''default: fail(8u); break;
            }
            break;
        }
        if(!budget) fail(8u);
        arrival[linear]=next;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(!linear){
            resume=arrival[0];
            for(uint t=1;t<count;t++){
                if(arrival[t]!=resume){fail(32u); resume=0; break;}
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint target=resume;
        if(!target) return;
        pc=target;
    }
    fail(8u);
}''']
