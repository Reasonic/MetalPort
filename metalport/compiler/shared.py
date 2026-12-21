"""State-machine synchronization for static and runtime CUDA shared storage."""
import re

from .ir import require


def words(spec):
    n,kind=spec
    return 2*n if kind=='i64' else n


def regions(fn, ops):
    table={}
    for field in fn.module.global_variables:
        match=re.fullmatch(r'\[(\d+) x (float|i32|i64|half|i8|i16|double)\]',str(field.global_value_type))
        matrix=re.fullmatch(r'\[(\d+) x \[(\d+) x (float|i32|double|i8|i16|i64)\]\]',str(field.global_value_type))
        # An extern byte array may back a float array. All GEP and memory
        # operations still have to use aligned 32-bit floating point cells.
        if str(field.global_value_type) in ('[0 x i8]','[0 x double]') and str(field.type)=='ptr addrspace(3)' and 'external ' in str(field):
            # An explicit byte-array GEP addresses individual cells.
            # Casts to float use the older word-addressed ABI.
            byte_index=any(re.search(r'getelementptr [^\n]*\[0 x i8\],[^\n]*@'+re.escape(field.name)+r'(?=\W)',str(op))
                           for op in ops if op.opcode=='getelementptr')
            table[field.name]=(0,'i8' if byte_index else 'float')
            # Keep the allocation in word units when the caller uses
            # aligned extern double storage for float pairs. Real double
            # arrays occupy two checked words per element.
            if str(field.global_value_type)=='[0 x double]' and any(
                    'double' in str(op).split('ptr',1)[0] and op.opcode in ('load','store')
                    for op in ops):
                table[field.name]=(0,'i64')
        if (str(field.global_value_type) in ('float','i32','i64') and str(field.type)=='ptr addrspace(3)'
                and ' undef' in str(field)):
            table[field.name]=(1,str(field.global_value_type))
        vectors=re.fullmatch(r'\[(\d+) x (?:\[(\d+) x )?%struct\.(float|int|uint)4\]\]?',str(field.global_value_type))
        if vectors and str(field.type)=='ptr addrspace(3)' and ' undef' in str(field):
            elem='float' if vectors[3]=='float' else 'i32'
            require(tuple(map(str,fn.module.get_struct_type('struct.'+vectors[3]+'4').elements))==(elem,)*4)
            table[field.name]=(int(vectors[1])*int(vectors[2] or 1)*4,elem)
        pairs=re.fullmatch(r'\[(\d+) x \[(\d+) x %struct\.float2\]\]',str(field.global_value_type))
        if pairs and str(field.type)=='ptr addrspace(3)' and ' undef' in str(field):
            require(tuple(map(str,fn.module.get_struct_type('struct.float2').elements))==('float','float'))
            count=int(pairs[1])*int(pairs[2])*2
            require(0<count<=16384,'Shared vector matrix exceeds memory limit')
            table[field.name]=(count,'float')
        cube=re.fullmatch(r'\[(\d+) x \[(\d+) x \[(\d+) x (i32|i8|i64|float)\]\]\]',str(field.global_value_type))
        if cube and str(field.type)=='ptr addrspace(3)' and ' undef' in str(field):
            table[field.name]=(int(cube[1])*int(cube[2])*int(cube[3]),cube[4])
        if matrix and str(field.type)=='ptr addrspace(3)' and ' undef' in str(field):
            count=int(matrix[1])*int(matrix[2])
            require(0<count<=16384,'Shared matrix exceeds memory limit')
            table[field.name]=(count,'i64' if matrix[3]=='double' else matrix[3])
        if match and not (match[1]=='0' and match[2] in ('i8','i16','double')) and str(field.type)=='ptr addrspace(3)' and (
                ' undef' in str(field) or match[1]=='0' and 'external ' in str(field)):
            require(match[2]!='half' or int(match[1])>0,'Expected static shared half array')
            table[field.name]=(int(match[1]),'i64' if match[2]=='double' else match[2])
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
                stride={'i64':8,'half':2,'i16':2,'i8':1}.get(table[key[1]][1],4)
                require(offset%stride==0 and 0<=offset<2**31,'Invalid shared offset')
                result.setdefault(key[1],{})[v]=offset//stride
    require(sum(table[name][0]==0 for name in result)<=1,'Multiple dynamic shared aliases')
    total=sum(words(table[name]) for name in result)
    require((total<=16384 or (total<=32768 and all(table[name][1]=='half' for name in result))) and (total<=3583 or all(table[name][0] for name in result)),
            'Shared storage exceeds backend bounds')
    return [(table[name],aliases) for name,aliases in result.items()]


def access(slot,idx,value,dtype,write,capacity):
    # Each phase reserves 4096 stamps. Low ten bits identify a lane.
    # Reads can share a cell, but a plain write requires a single owner
    # for the phase. This permits reductions like x[lane] += x[lane+s].
    if dtype in ('ushort','uchar'):
        code=access(slot,idx,f'uint({value})' if write else 'narrow', 'uint',write,capacity)
        return code if write else ['{uint narrow;']+code+[f'{value}={dtype}(narrow);'+'}']
    if dtype=='half':
        word=f'uint(as_type<ushort>({value}))' if write else 'bits16'
        code=access(slot,idx,word,'uint',write,capacity)
        if write:
            return code
        return ['{uint bits16;']+code+[f'{value}=as_type<half>(ushort(bits16));'+'}']
    if dtype=='ulong':
        # Both words have the same phase and lane. Check before doubling.
        bound=f'{capacity}ul' if capacity else '(MP_SHARED_SIZE/2ul)'
        code=[f'if(ulong({idx})>={bound})'+'{fail(1u);return;}','{']
        if not write:
            code.append('uint lo,hi;')
        for j,name in enumerate(('lo','hi')):
            word=f'uint(({value})>>{32*j})' if write else name
            code.extend(access(slot,f'(2ul*ulong({idx})+{j}ul)',word,'uint',write,2*capacity))
        if not write:
            code.append(f'{value}=ulong(lo)|(ulong(hi)<<32);')
        return code+['}']
    offset=f'uint({idx})'
    bound=f'{capacity}ul' if capacity else 'MP_SHARED_SIZE'
    cell=f'&stamp{slot}[{offset}]'
    tag='base+2048u+linear' if write else 'base+linear'
    code=[f'if(ulong({idx})>={bound})'+'{fail(1u); return;}','{',
          'uint base=4096u*phase;',
          f'uint prior=atomic_fetch_max_explicit({cell},{tag},memory_order_relaxed);']
    if write:
        code+=['if(prior>=base && prior!=base+linear && prior!=base+2048u+linear){fail(16u);return;}',
               f'atomic_store_explicit(&cell{slot}[{offset}],as_type<uint>({value}),memory_order_relaxed);']
    else:
        code+=['if(!prior || (prior>=base+2048u && prior!=base+2048u+linear)){fail(16u);return;}',
               'if(prior>=base && prior<base+1024u && prior!=base+linear){',
               # A write between the two claims must also be rejected.
               f'uint shared_read=atomic_fetch_max_explicit({cell},base+1024u,memory_order_relaxed);',
               'if(shared_read>=base+2048u){fail(16u);return;}}',
               f'{value}=as_type<{dtype}>(atomic_load_explicit(&cell{slot}[{offset}],memory_order_relaxed));']
    return code+['}']


def counter_update(cell,src,dst,method):
    """Return the old word from the successful update, retrying weak CAS."""
    require(method in ('inc','dec'))
    expr=('old>=limit ? 0u : old+1u' if method=='inc'
          else '(old==0u || old>limit) ? limit : old-1u')
    return [f'uint limit=uint({src});',
            f'uint old=atomic_load_explicit({cell},memory_order_relaxed);',
            'for(uint attempt=0;;attempt++){',
            'if(attempt>=65536u){fail(8u);return;}',
            f'uint next_word={expr};',
            f'if(atomic_compare_exchange_weak_explicit({cell},&old,next_word,memory_order_relaxed,memory_order_relaxed))break;',
            '}',f'{dst}=old;']


def atomic(slot,idx,src,dst,op,capacity,compare=None):
    bound=f'{capacity}ul' if capacity else 'MP_SHARED_SIZE'
    code=[f'if(ulong({idx})>={bound})'+'{fail(1u); return;}','{',
          f'uint prior=atomic_fetch_max_explicit(&stamp{slot}[{idx}],4096u*phase+3072u,memory_order_relaxed);',
          'if(!prior || (prior>=4096u*phase && prior!=4096u*phase+3072u)){fail(16u);return;}',
          f'auto cell=&cell{slot}[{idx}];']
    if op in ('inc','dec'):
        code.extend(counter_update('cell',src,dst,op))
    elif op=='cas':
        code.extend(compare_exchange(dst,compare,src,'cell',False))
    elif op in ('umin','umax'):
        code.append(f'{dst}=atomic_fetch_{op[1:]}_explicit(cell,uint({src}),memory_order_relaxed);')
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
    total=sum(map(words,slots.values()))
    spill=total>3583
    if spill:
        # Two independent words per element for data and race tracking.
        prefix.append(f'uint base_addr={2*total}u*(group_id.x+groups.x*(group_id.y+groups.y*group_id.z));')
    offset=0
    for slot,spec in slots.items():
        n=words(spec)
        if spill:
            prefix.append(f'device atomic_uint *cell{slot}=scratch+base_addr+{offset}u, *stamp{slot}=cell{slot}+{n}u;')
            offset+=2*n
        else:
            n=n or 'MP_SHARED_SIZE'
            prefix.append(f'threadgroup atomic_uint cell{slot}[{n}],stamp{slot}[{n}];')
        prefix.append(f'for(uint t=linear;t<{n};t+=count) atomic_store_explicit(&stamp{slot}[t],0u,memory_order_relaxed);')
    source=prefix+['''threadgroup_barrier(mem_flags::mem_threadgroup);
    // A retired guard lane still joins both physical barriers. Its
    // sentinel never selects a continuation or hides a normal exit.
    bool idle=false, touched=false;
    const uint retired=0xffffffffu;
    uint pc=0, budget=(groups.x*groups.y*groups.z*count <= 1024u ? 524288u : 131072u);
    for(uint phase=1;phase<=16384;phase++){
        uint next=0;
        while(!idle && budget>0){
            --budget;
            switch(pc){''',
        *(line.replace('return;', 'break;') for line in body),
        '''default: fail(8u); break;
            }
            break;
        }
        if(!budget) fail(8u);
        // First check each SIMD group in parallel. A group of retired
        // guards contributes no continuation to the block-wide vote.
        uint lowest=simd_min(idle ? retired : next);
        uint highest=simd_max(idle ? 0u : next);
        if(!simd_lane){
            if(lowest!=retired && lowest!=highest){fail(32u);lowest=0u;}
            arrival[simd_id]=lowest;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(!linear){
            uint agreed=retired;
            for(uint t=0;t<simd_count;t++){
                uint token=arrival[t];
                if(token==retired) continue;
                if(agreed==retired) agreed=token;
                else if(token!=agreed){fail(32u); agreed=0; break;}
            }
            resume=agreed==retired ? 0u : agreed;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint target=resume;
        if(!target) return;
        pc=target;
    }
    fail(8u);
}''']
    if spill:
        return [line.replace('mem_flags::mem_threadgroup','mem_flags::mem_threadgroup | mem_flags::mem_device') for line in source]
    return source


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


def synchronized_loops(blocks,ptr,shared):
    """End an iteration before reusing a shared tile in a synchronized loop.

    A backedge is eligible when its header dominates the latch and a CTA
    barrier inside the loop dominates the latch too. Keep the runtime vote
    at the new rendezvous, so a nonuniform loop still fails transactionally.
    """
    parents={b:set() for b in blocks}
    barriers=set()
    for block in blocks:
        ops=list(block.instructions)
        if any(i.opcode=="call" and list(i.operands)[-1].name in (
               "llvm.nvvm.barrier0","llvm.nvvm.barrier.cta.sync.aligned.all") for i in ops):
            barriers.add(block)
        for target in ops[-1].operands:
            if target.value_kind.name=="basic_block":
                parents[target].add(block)
    if not barriers:
        return set(),set()
    dom={b:set(blocks) if parents[b] else {b} for b in blocks}
    changed=True
    while changed:
        changed=False
        for b,preds in parents.items():
            if preds:
                current={b}|set.intersection(*(dom[p] for p in preds))
                if current!=dom[b]:
                    dom[b]=current
                    changed=True
    latches={latch for header,preds in parents.items() for latch in preds
            if header in dom[latch] and any(header in dom[barrier] for barrier in barriers & dom[latch])}

    # A predicated tile fill may rejoin the consumer before the loop
    # barrier. Fence the join only when it reloads the same shared pointer
    # and is mandatory on the way to a synchronized backedge.
    joins=set()
    for block,preds in parents.items():
        if len(preds)<2 or not any(block in dom[l] for l in latches):
            continue
        first=next((i for i in block.instructions if i.opcode!='phi'),None)
        if first is None or first.opcode!='load':
            continue
        address,=first.operands
        if ptr.get(address) in shared and any(i.opcode=='store' and list(i.operands)[1]==address
                for pred in preds if block not in dom[pred] for i in pred.instructions):
            joins.add(block)
    return latches,joins


def broadcast_joins(blocks,ptr,shared):
    """Find uniform shared broadcasts at reduction exits.

    Clang can place the broadcast in a separate block. Every predecessor
    must have completed a block barrier and done no memory work since.
    Only the first non-PHI instruction may be the broadcast. The extra
    rendezvous retains the normal divergence and initialization checks.
    """
    incoming={b:set() for b in blocks}
    fenced=set()
    for block in blocks:
        ops=list(block.instructions)
        term=ops[-1]
        for edge in term.operands:
            if edge.value_kind.name=='basic_block':
                incoming[edge].add(block)
        if term.opcode!='br':
            continue
        for op in reversed(ops[:-1]):
            if op.opcode in ('add','sub','icmp','lshr','ashr','and','or','xor','sdiv','udiv','zext','trunc'):
                continue
            if op.opcode=='call' and list(op.operands)[-1].name.startswith('llvm.nvvm.read.ptx.sreg.'):
                continue
            if op.opcode=='call' and list(op.operands)[-1].name in (
                    'llvm.nvvm.barrier0','llvm.nvvm.barrier.cta.sync.aligned.all'):
                fenced.add(block)
            break
    result=set()
    for block,parents in incoming.items():
        if len(parents)<2 or not parents.issubset(fenced):
            continue
        inst=next(op for op in block.instructions if op.opcode!='phi')
        if inst.opcode=='load':
            pointer,=inst.operands
            if pointer.is_constant and ptr.get(pointer) in shared:
                result.add(inst)
    return result
