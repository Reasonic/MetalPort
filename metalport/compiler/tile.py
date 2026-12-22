"""Triton's SM89 scratch and warp primitives, lowered to checked Metal operations."""
import re

from .ir import require, _type

TYPES={'<2 x i16>':'ushort2','i4':'uint','ptr addrspace(3)':'long','<1 x i32>':'uint','<1 x i16>':'ushort',
       '<2 x float>':'float2','<2 x i1>':'bool2','<2 x i32>':'uint2','{ i32, i32 }':'uint2','{ i32, i32, i32, i32 }':'uint4',
       '{ float, float, float, float }':'float4'}
_LDS='ptr asm sideeffect "@$2 ld.shared.b32 $0, [ $1 + 0 ];", "=r,r,b"'
_STS='ptr asm sideeffect "@$2 st.shared.b32 [ $0 + 0 ], $1;", "r,r,b"'
_LD16=r'ptr asm sideeffect "mov.u16 $0, 0x0;\0A\09ld.global.b16 { $0 }, [ $1 + 0 ];", "=c,l"'
_LOADS={_LD16.replace('.u16 ',f'.u{n} ').replace('.b16 ',f'.b{n} ').replace('=c,l',f'={reg},l'):f'i{n}'
        for n,reg in ((16,'c'),(32,'r'),(64,'l'))}
_ST32='ptr asm sideeffect "st.global.b32 [ $1 + 0 ], { $0 };", "r,l"'
_STORES={_ST32.replace('.b32 ',f'.b{n} ').replace('"r,l"',f'"{reg},l"'):f'i{n}'
         for n,reg in ((16,'c'),(32,'r'),(64,'l'))}
_LDM='ptr asm sideeffect "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,r"'
_LDM2='ptr asm sideeffect "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {$0, $1}, [$2];", "=r,=r,r"'
_TRANS2=_LDM2.replace('x2.shared','x2.trans.shared')
_TRANS=_LDM.replace('x4.shared','x4.trans.shared')
_MMA=('ptr asm sideeffect "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 '
      '{ $0, $1, $2, $3 }, { $8, $9, $10, $11 }, { $12, $13 }, { $4, $5, $6, $7 };", '
      '"=f,=f,=f,=f,0,1,2,3,r,r,r,r,r,r"')


_DOT={_MMA:'half',_MMA.replace('.f16.f16.', '.bf16.bf16.'):'bfloat'}


# Triton emits these with an explicit source byte count (zero for a
# masked tile). Only the upstream global-to-shared ABI is accepted.
_COPIES={
    f'ptr asm sideeffect "cp.async.{policy}.shared.global [ $0 + 0 ], [ $1 + 0 ], {width:#x}, $2;", "r,l,r"':width
    for policy,width in (('ca',4),('ca',8),('cg',16),('ca',16))
}


def copy_tile(g,i,args,width):
    # A synchronous copy completes no later than the corresponding wait.
    # Commits and waits are per issuing lane; retain every CTA barrier.
    require(g.capacity>=width and _type(i)=='void' and
            [_type(a) for a in args]==['ptr addrspace(3)','ptr addrspace(1)','i32'],
            'Expected a global to shared tile copy')
    dest,src,count=args
    slot=g.ptr.get(src)
    stride=4 if slot in g.tile32 else 2
    access=('read','i32' if stride==4 else 'half')
    # The Metal storage ABI is uint or ushort. The shared tile always
    # consists of checked 16-bit words in the original byte order.
    word=(f'((b{slot}[src/4ul+k/2u]>>((k%2u)*16u))&65535u)' if stride==4
          else f'uint(b{slot}[src/2ul+k])')
    require(g.ptr.get(dest)==-1 and slot is not None and 0<=slot<len(g.args)
            and slot not in g.mixed and src not in g.offset_choices and src not in g.load_choices
            and g.access.setdefault(slot,access)==access,
            'Expected a typed read-only tile source')
    g.code.extend(['{',f'ulong dst=ulong({g.value(dest)}), src=ulong({g.value(src)});',
        f'uint bytes=uint({g.value(count)});',
        f'if(dst%{width}ul || dst>{g.capacity-width}ul || (bytes && '
        f'(bytes!={width}u || src%{width}ul || src/{stride}ul>ulong(n{slot}) || {width//stride}ul>ulong(n{slot})-src/{stride}ul)))'
        +'{fail(1u);return;}',
        f'for(uint k=0;k<{width//2}u;++k)'+'{',
        f'uint bits=bytes ? {word} : 0u;',
        *store_word(g,'uint(dst/2ul)+k','bits'),'}}'])


_DIRECT_BYTES=12288
_MAX_BYTES=23040
# With whole 64-byte chunks the initialization map takes one 32-bit word
# per chunk. Include the continuation machine's 1024 arrivals and resume.
def _packed_fits(capacity):
    return (capacity%64==0 and capacity+capacity//16+4100<=32768)


def store_word(g,index,value):
    if g.capacity<=_DIRECT_BYTES:
        return [f'atomic_store_explicit(tile+({index}),uint({value})&65535u,memory_order_relaxed);']
    # Neighboring halves may be written by distinct lanes. Preserve the
    # other half on both operations. Initialization is tracked separately.
    return ['{',f'uint word_idx={index};',
        'uint shift=(word_idx&1u)*16u;',
        'auto cell=tile+(word_idx>>1);',
        'atomic_fetch_and_explicit(cell,~(65535u<<shift),memory_order_relaxed);',
        f'atomic_fetch_or_explicit(cell,(uint({value})&65535u)<<shift,memory_order_relaxed);',
        'atomic_fetch_or_explicit(tile_init+(word_idx>>5),1u<<(word_idx&31u),memory_order_relaxed);','}']


def load_word(g,index,name):
    if g.capacity<=_DIRECT_BYTES:
        return [f'uint {name}=atomic_load_explicit(tile+({index}),memory_order_relaxed);',
                f'if({name}>65535u)'+'{fail(16u);return;}']
    return [f'uint {name};', '{', f'uint word_idx={index};',
        'uint mask=atomic_load_explicit(tile_init+(word_idx>>5),memory_order_relaxed);',
        'if(!(mask & (1u<<(word_idx&31u)))){fail(16u);return;}',
        'uint pair=atomic_load_explicit(tile+(word_idx>>1),memory_order_relaxed);',
        f'{name}=(pair>>((word_idx&1u)*16u))&65535u;', '}']


def configure(gen,capacity):
    require(gen.warps and not gen.shared and 0<capacity and capacity%2==0 and (capacity<=_MAX_BYTES or _packed_fits(capacity)),
            'Invalid Triton shared memory size')
    for i in gen.ops:
        for v in i.operands:
            if _type(v)!='ptr addrspace(3)':
                continue
            if v.value_kind.name=='global_variable' and v.name=='global_smem':
                offset=0
            elif v.value_kind.name=='constant_expr':
                m=re.fullmatch(r'ptr addrspace\(3\) getelementptr (?:(?:inbounds|nuw|nusw) )*\(i8, ptr addrspace\(3\) @global_smem, i32 (\d+)\)',str(v))
                require(m,'Unknown scratch base')
                offset=int(m[1])
                require(offset<capacity,'Scratch offset exceeds allocation')
            else:
                continue
            gen.ptr[v]=-1
            gen.env[v]=f'{offset}L'
    if capacity<=_DIRECT_BYTES:
        arrays=[('tile',capacity//2,65536)]
    else:
        arrays=[('tile',(capacity+3)//4,0),('tile_init',(capacity+63)//64,0)]
    for name,n,initial in arrays:
        gen.declarations.extend([f'threadgroup atomic_uint {name}[{n}];',
            f'for (uint p=lane.x;p<{n}u;p+=size.x) atomic_store_explicit({name}+p,{initial}u,memory_order_relaxed);'])
    gen.declarations.append('threadgroup_barrier(mem_flags::mem_threadgroup);')


def scratch_source(g):
    # Unrolled shared-memory schedules can have thousands of guard branches.
    # Keep checks out of the continuation machine. Invalid reads yield zero,
    # invalid writes do nothing and either error discards the whole launch.
    if not g.capacity or not g.outline_checks:
        return ''
    params='threadgroup atomic_uint* tile, '
    if g.capacity>_DIRECT_BYTES:
        params+='threadgroup atomic_uint* tile_init, '
    params+='device atomic_uint* errors, ulong addr'
    lines=[]
    for size in (2,4):
        if size>g.capacity:
            continue
        for write in (True,False):
            decl='void mp_tile_put' if write else 'uint mp_tile_get'
            extra=', uint bits' if write else ''
            stop='return;' if write else 'return 0u;'
            lines.extend([f'__attribute__((noinline)) {decl}{size}({params}{extra})'+'{',
                f'if((addr&1ul) || addr>{g.capacity-size}ul)'+'{fail(1u);'+stop+'}'])
            for j in range(size//2):
                index=f'uint(addr/2ul)+{j}u'
                if write:
                    lines.extend(store_word(g,index,f'bits>>{16*j}u'))
                else:
                    lines.extend(line.replace('return;',stop) for line in load_word(g,index,f't{j}'))
            if not write:
                lines.append('return t0;' if size==2 else 'return t0|(t1<<16);')
            lines.append('}')
    return '\n'.join(lines)


def access(g,offset,expr,size,write=False,cast=False):
    # The trusted Triton schedule synchronizes shared memory between phases.
    require(size<=g.capacity,'Scratch access exceeds allocation')
    if g.outline_checks and size in (2,4):
        args='tile,tile_init' if g.capacity>_DIRECT_BYTES else 'tile'
        args+=f',errors,ulong({offset})'
        if write:
            g.code.append(f'mp_tile_put{size}({args},uint({expr}));')
        else:
            op=f'mp_tile_get{size}({args})'
            if cast:
                op=f'as_type<float>({op})'
            g.code.append(f'{expr}={op};')
        return
    out=g.code.append
    out('{')
    out(f'long addr={offset}; if((ulong(addr)&1ul) || ulong(addr)>{g.capacity-size}ul)'
        +'{fail(1u);return;}')
    for j in range(size//2):
        index=f'uint(addr/2)+{j}u'
        g.code.extend(store_word(g,index,f'uint({expr})>>{j*16}u') if write else load_word(g,index,f't{j}'))
    if not write:
        rhs={2:'ushort(t0)',4:'(t0|(t1<<16))',8:'uint2(t0|(t1<<16),t2|(t3<<16))'}[size]
        if cast:
            rhs=f'as_type<float>({rhs})'
        out(f'{expr}={rhs};')
    out('}')


def memory(g,i,ptr,data):
    index=g.value(ptr)
    kind=_type(i if data is None else data)
    if kind=='<2 x i16>':
        for lane in range(2):
            word = f'{g.env[i] if data is None else g.value(data)}[{lane}]'
            access(g,f'({index})+{2*lane}L',word,2,write=data is not None)
        return
    if kind in ('<2 x i32>', '<4 x i32>', '<4 x float>'):
        for j in range(int(kind[1])):
            base=f'({index})+{4*j}L'
            if data is None:
                access(g,base,f'{g.env[i]}[{j}]',4,cast='float' in kind)
            else:
                word=f'as_type<uint>({g.value(data)}[{j}])'
                access(g,base,word,4,True)
        return
    if data is None:
        size={'float':4,'i32':4}.get(_type(i))
        require(size,'Unsupported scratch read')
        access(g,index,g.env[i],size,cast=_type(i)=='float')
    else:
        rhs=g.value(data)
        kind=_type(data)
        if kind in ('float','i32'):
            access(g,index,f'as_type<uint>({rhs})',4,True)
            return
        require(kind in ('<1 x i16>','<1 x i32>','<2 x float>'),'Unsupported scratch store')
        if kind=='<1 x i16>':
            access(g,index,rhs,2,True)
        else:
            for j in range(2 if kind=='<2 x float>' else 1):
                bits=f'as_type<uint>({rhs}[{j}])' if kind=='<2 x float>' else rhs
                access(g,f'{index}+{4*j}L',bits,4,True)


def vector(g,i,args):
    op=i.opcode
    dst=g.env[i]
    out=g.code.append
    if op=='ptrtoint':
        require(g.ptr[args[0]]==-1 and _type(i)=='i32')
        out(f'{dst}=uint({g.value(args[0])});')
    elif op=='extractvalue':
        m=re.search(r'\},? [^,]+, ([0-3])(?:,|$)',str(i))
        require(m and _type(args[0]) in TYPES)
        out(f'{dst}={g.value(args[0])}[{m[1]}];')
    else:
        require(args[-1].value_kind.name=='constant_int')
        index=args[-1].get_constant_value()
        if op=='extractelement':
            require(_type(args[0]) in ('<2 x i32>','<2 x float>','<2 x i1>','<2 x i16>') and index<2)
            out(f'{dst}={g.value(args[0])}[{index}];')
        elif _type(i) in ('<1 x i16>','<1 x i32>'):
            require(index==0)
            out(f'{dst}={g.value(args[1])};')
        else:
            require(_type(i) in ('<2 x float>','<2 x i32>','<2 x i1>','<2 x i16>') and index<2)
            if args[0].value_kind.name!='poison_value':
                out(f'{dst}={g.value(args[0])};')
            out(f'{dst}[{index}]={g.value(args[1])};')


def intrinsic(g,i,asm,args):
    types=[_type(a) for a in args]
    v=g.value
    out=g.code.append
    # Libdevice range reduction accumulates a 32-bit limb and its carry.
    if asm==r'ptr asm "{\0A\09mad.lo.cc.u32   $0, $2, $3, $4;\0A\09madc.hi.u32     $1, $2, $3,  0;\0A\09}", "=r,=r,r,r,r"':
        require(types==['i32']*3 and _type(i)=='{ i32, i32 }')
        a,b,c=map(v,args)
        out('{'+f'ulong acc=ulong({a})*ulong({b})+ulong({c});')
        out(f'{g.env[i]}=uint2(uint(acc),uint(acc>>32ul));'+'}')
        return True
    if len(g.blocks)>1 and (asm in (_LDM,_TRANS,_LDM2,_TRANS2) or asm in _DOT):
        # The outer continuation machine checks block barriers. Each matrix
        # instruction additionally requires all 32 lanes at this program point.
        out('if(simd_sum(1u)!=32u){fail(64u);return;}')
    if asm=='ptr asm sideeffect "ldmatrix.sync.aligned.m8n8.x1.shared.b16 {$0}, [$1];", "=r,r"':
        require(g.capacity and types==['i32'] and _type(i)=='i32')
        if args[0].value_kind.name=='constant_expr':
            require(str(args[0])=='i32 ptrtoint (ptr addrspace(3) @global_smem to i32)')
            base='0u'
        else:
            base=v(args[0])
        out('if(simd_sum(1u)!=32u){fail(64u);return;}')
        out('{uint row=(lane.x%32u)/4u, col=lane.x%4u;')
        out(f'long base=long(simd_shuffle(uint({base}),ushort(row)));')
        out('if(base%16L){fail(1u);return;}')
        access(g,'base+4L*long(col)',g.env[i],4)
        out('}')
    elif asm in _COPIES:
        copy_tile(g,i,args,_COPIES[asm])
    elif asm in _LOADS:
        require(types==['ptr addrspace(1)'] and _type(i)==_LOADS[asm])
        g.memory(i,args[0])
    elif asm in _STORES:
        require(types==[_STORES[asm],'ptr addrspace(1)'] and _type(i)=='void')
        g.memory(i,args[1],args[0])
    elif asm in (_LDS,_STS):
        require(g.capacity and g.ptr[args[0]]==-1 and _type(args[-1])=='i1')
        if asm==_LDS:
            require(len(args)==2 and _type(i)=='i32')
            out(f'{g.env[i]}=0u;')
        else:
            require(len(args)==3 and types[1]=='<1 x i32>')
        out(f'if({v(args[-1])})'+'{')
        memory(g,i,args[0],args[1] if asm==_STS else None)
        out('}')
    elif asm in (_LDM,_TRANS,_LDM2,_TRANS2):
        matrices=2 if asm in (_LDM2,_TRANS2) else 4
        result='{ i32, i32 }' if matrices==2 else '{ i32, i32, i32, i32 }'
        require(g.capacity and types==['i32'] and _type(i)==result)
        # Each eight-lane group supplies the row bases of an 8x8 tile.
        # Each lane receives two adjacent halves per tile, packed in a uint.
        out('{uint row=(lane.x%32u)/4u, col=2u*(lane.x%4u);')
        out(f'for(uint m=0;m<{matrices};m++)'+'{ushort2 pair;')
        out('for(uint j=0;j<2;j++){')
        r,c=('col+j','row') if asm in (_TRANS,_TRANS2) else ('row','col+j')
        out(f'long base=long(simd_shuffle({v(args[0])},ushort(8*m+{r})));')
        access(g,f'base+2L*long({c})','pair[j]',2)
        out('}'+f'{g.env[i]}[m]=as_type<uint>(pair);'+'}}')
    elif asm in _DOT:
        require(getattr(g,'matrix_kind',_DOT[asm])==_DOT[asm],'Mixed matrix types')
        g.matrix_kind=_DOT[asm]
        require(types==['float']*4+['i32']*6 and _type(i)=='{ float, float, float, float }')
        out(f'{g.env[i]}=mp_mma(lane.x%32u,float4('+','.join(map(v,args[:4]))+
            '),uint4('+','.join(map(v,args[4:8]))+'),uint2('+','.join(map(v,args[8:]))+'));')
    else:
        return False
    return True


# Compute each four-element accumulator using the warp fragment layout.
# Shuffles gather K pairs independently of the SIMD group's position.
MMA="""
inline float4 mp_mma(uint lane,float4 acc,uint4 a,uint2 b) {
    uint row=lane/4, col=(lane%4)*2;
    for(uint h=0;h<2;h++){
        for(uint pair=0;pair<4;pair++){
            half2 a0=as_type<half2>(simd_shuffle(a[2*h],ushort(row*4+pair)));
            half2 a1=as_type<half2>(simd_shuffle(a[2*h+1],ushort(row*4+pair)));
            half2 b0=as_type<half2>(simd_shuffle(b[h],ushort(col*4+pair)));
            half2 b1=as_type<half2>(simd_shuffle(b[h],ushort((col+1)*4+pair)));
            for(uint j=0;j<2;j++){
                acc=fma(float4(a0[j],a0[j],a1[j],a1[j]),
                        float4(b0[j],b1[j],b0[j],b1[j]),acc);
            }
        }
    }
    return acc;
}
"""


MATRIX="""
#include <metal_simdgroup_matrix>
inline float4 mp_mma(uint lane,float4 acc,uint4 a,uint2 b) {
    uint row=(lane&16u)/4+(lane&6u)/2, pair=(lane&8u)/4+(lane&1u);
    ushort from=ushort(4*row+pair);
    ushort back=ushort((lane&17u)+((lane&12u)>>1)+((lane&2u)<<2));
    simdgroup_float8x8 c0,c1;
    for(int j=0;j<2;j++){
        c0.thread_elements()[j]=simd_shuffle(acc[j],from);
        c1.thread_elements()[j]=simd_shuffle(acc[j+2],from);
    }
    for(uint h=0;h<2;h++){
        simdgroup_half8x8 ma0,ma1,mb;
        half2 a0=as_type<half2>(simd_shuffle(a[2*h],from));
        half2 a1=as_type<half2>(simd_shuffle(a[2*h+1],from));
        for(uint j=0;j<2;j++){
            ma0.thread_elements()[j]=a0[j];
            ma1.thread_elements()[j]=a1[j];
            ushort src=ushort((2*pair+j)*4+row/2);
            mb.thread_elements()[j]=as_type<half2>(simd_shuffle(b[h],src))[row%2];
        }
        simdgroup_multiply_accumulate(c0,ma0,mb,c0);
        simdgroup_multiply_accumulate(c1,ma1,mb,c1);
    }
    return float4(simd_shuffle(c0.thread_elements()[0],back),simd_shuffle(c0.thread_elements()[1],back),
                  simd_shuffle(c1.thread_elements()[0],back),simd_shuffle(c1.thread_elements()[1],back));
}
"""

def matrix_source(kind, native=False):
    """Use the storage type specified by the verified MMA opcode."""
    require(kind in ('half','bfloat'))
    return (MATRIX if native else MMA).replace('half',kind)


def pair(g,i,args):
    """Two-lane arithmetic emitted by LLVM's straight-line vectorizer."""
    op=i.opcode
    t=_type(i)
    if t=='<2 x i16>':
        require(op=='shufflevector' and all(_type(a)==t for a in args))
        mask=str(i).split('<2 x i32> ')[-1].split(', !')[0].strip()
        match=re.fullmatch(r'<i32 ([0-3]), i32 ([0-3])>',mask)
        require(match,'Expected a fully defined shuffle')
        values=[f'{g.value(args[k//2])}[{k%2}]' for k in map(int,match.groups())]
        return f'ushort2({values[0]},{values[1]})'
    require(t in ('<2 x i32>','<2 x float>') and _type(args[0])==t)
    x=g.value(args[0])
    if op=='shufflevector':
        require(args[1].value_kind.name=='poison_value')
        mask=str(i).split('<2 x i32> ')[-1].split(', !')[0].strip()
        if mask=='zeroinitializer':
            return f'{x}.xx'
        m=re.fullmatch(r'<i32 ([01]|poison), i32 ([01]|poison)>',mask)
        require(m,'Unsupported shuffle mask')
        return f'{x}.'+''.join('y' if idx=='1' else 'x' for idx in m.groups())
    require(t=='<2 x i32>')
    y=g.value(args[1])
    if op in ('shl','lshr','ashr'):
        g.code.append(f'if(any({y}>=32u))'+'{fail(4u);return;}')
        if op=='ashr':
            return f'uint2(int2({x}) >> {y})'
        symbol='<<' if op=='shl' else '>>'
        return f'({x} {symbol} {y})'
    require(op in ('sdiv','srem','udiv','urem'))
    g.code.append(f'if(any({y}==0u))'+'{fail(4u);return;}')
    if op[0]=='s':
        g.code.append(f'if(any(({x}==2147483648u) & ({y}==4294967295u)))'+'{fail(4u);return;}')
        x,y=f'int2({x})',f'int2({y})'
    symbol='/' if op.endswith('div') else '%'
    return f'uint2({x} {symbol} {y})'
