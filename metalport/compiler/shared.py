"""State-machine synchronization for static and runtime CUDA shared storage."""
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
            # Clang can fold an address into a constant byte GEP. Preserve its
            # allocation identity so folded and dynamic accesses share stamps.
            text=str(v)
            folded=re.fullmatch(r'ptr getelementptr (?:(?:inbounds|nuw|nusw) )*\(i8, (ptr .+), i64 (-?\d+)\)',text)
            key=re.fullmatch(r'ptr addrspacecast \(ptr addrspace\(3\) @([a-zA-Z0-9_.$]+) to ptr\)',
                             folded[1] if folded else text)
            if key and key[1] in table:
                offset=int(folded[2]) if folded else 0
                require(offset%4==0 and 0<=offset<2**31,'Invalid shared offset')
                result.setdefault(key[1],{})[v]=offset//4
    require(sum(table[name][0]==0 for name in result)<=1,'Multiple dynamic shared aliases')
    require(sum(table[name][0] for name in result)<=3583,'Shared-memory tracking exceeds 28 KiB')
    return [(table[name],aliases) for name,aliases in result.items()]


def access(slot,idx,value,dtype,write,capacity):
    # Track read, exclusive plain store and contended atomic phases.
    # Reject cross-mode races regardless of which participant arrived first.
    offset=f'uint({idx})'
    bound=f'{capacity}ul' if capacity else 'MP_SHARED_SIZE'
    code=[f'if(ulong({idx})>={bound})'+'{fail(1u); return;}','{']
    tag='4u*phase+1u' if write else '4u*phase'
    code.append(f'uint prior=atomic_fetch_max_explicit(&stamp{slot}[{offset}],{tag},memory_order_relaxed);')
    if write:
        code+=['if(prior>=4u*phase){fail(16u);return;}',
               f'atomic_store_explicit(&cell{slot}[{offset}],as_type<uint>({value}),memory_order_relaxed);']
    else:
        code+=['if(!prior || prior>4u*phase){fail(16u);return;}',
               f'{value}=as_type<{dtype}>(atomic_load_explicit(&cell{slot}[{offset}],memory_order_relaxed));']
    return code+['}']


def atomic(slot,idx,src,dst,op,capacity,compare=None):
    bound=f'{capacity}ul' if capacity else 'MP_SHARED_SIZE'
    code=[f'if(ulong({idx})>={bound})'+'{fail(1u); return;}','{',
          f'uint prior=atomic_fetch_max_explicit(&stamp{slot}[{idx}],4u*phase+2u,memory_order_relaxed);',
          'if(!prior || (prior>=4u*phase && prior!=4u*phase+2u)){fail(16u);return;}',
          f'threadgroup atomic_uint *cell=&cell{slot}[{idx}];']
    if op=='cas':
        code.extend(compare_exchange(dst,compare,src,'cell',False))
    elif op in ('add','xchg','or','xor','and'):
        method='exchange' if op=='xchg' else 'fetch_'+op
        code.append(f'{dst}=atomic_{method}_explicit(cell,{src},memory_order_relaxed);')
    else:
        expr=(f'as_type<uint>(as_type<float>(old)+{src})' if op=='fadd'
              else f'uint({op}(int(old),int({src})))')
        cast='as_type<float>' if op=='fadd' else 'uint'
        code+=['uint old=atomic_load_explicit(cell,memory_order_relaxed);',
               'bool done=false; for(uint attempt=0;attempt<4096;attempt++){',
               f'uint next_value={expr};',
               'if(atomic_compare_exchange_weak_explicit(cell,&old,next_value,memory_order_relaxed,memory_order_relaxed)){done=true;break;}}',
               'if(!done){fail(8u);return;}',f'{dst}={cast}(old);']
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


def compare_exchange(dst,compare,value,address,signed):
    """Retry spurious weak-CAS failures. Return the original value and success."""
    t='int' if signed else 'uint'
    return [f'{t} expected={t}({compare}); bool complete=false;',
            'for(uint attempt=0;attempt<4096;attempt++){',
            f'bool exchanged=atomic_compare_exchange_weak_explicit({address},&expected,{t}({value}),'
            'memory_order_relaxed,memory_order_relaxed);',
            f'if(exchanged || expected!={t}({compare}))'+'{',
            f'{dst}=uint2(uint(expected),uint(exchanged));complete=true;break;'+'}}',
            'if(!complete){fail(8u);return;}']
