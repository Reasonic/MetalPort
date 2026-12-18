"""Triton's SM89 scratch and warp primitives, lowered to checked Metal operations."""
import re

from .ir import require, _type

TYPES={'i4':'uint','ptr addrspace(3)':'long','<1 x i32>':'uint','<1 x i16>':'ushort',
       '<2 x float>':'float2','<2 x i1>':'bool2','<2 x i32>':'uint2','{ i32, i32, i32, i32 }':'uint4',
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
_TRANS=_LDM.replace('x4.shared','x4.trans.shared')
_MMA=('ptr asm sideeffect "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 '
      '{ $0, $1, $2, $3 }, { $8, $9, $10, $11 }, { $12, $13 }, { $4, $5, $6, $7 };", '
      '"=f,=f,=f,=f,0,1,2,3,r,r,r,r,r,r"')


_DOT={_MMA:'half',_MMA.replace('.f16.f16.', '.bf16.bf16.'):'bfloat'}


def configure(gen,capacity):
    require(gen.warps and not gen.shared and 0<capacity<=12288 and capacity%2==0,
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
    gen.declarations.extend([f'threadgroup atomic_uint tile[{capacity//2}];',
        f'for (uint p=lane.x;p<{capacity//2}u;p+=size.x) atomic_store_explicit(tile+p,65536u,memory_order_relaxed);',
        'threadgroup_barrier(mem_flags::mem_threadgroup);'])


def access(g,offset,expr,size,write=False,cast=False):
    # One atomic cell per 16-bit word. Its high bit records uninitialized
    # scratch. Trust the upstream schedule for synchronization between phases.
    require(size<=g.capacity,'Scratch access exceeds allocation')
    out=g.code.append
    out('{')
    out(f'long addr={offset}; if((ulong(addr)&1ul) || ulong(addr)>{g.capacity-size}ul)'
        +'{fail(1u);return;}')
    for j in range(size//2):
        p=f'tile+uint(addr/2)+{j}u'
        if write:
            out(f'atomic_store_explicit({p},uint({expr})&65535u,memory_order_relaxed);')
        else:
            out(f'uint t{j}=atomic_load_explicit({p},memory_order_relaxed);')
            out(f'if(t{j}>65535u)'+'{fail(16u);return;}')
    if not write:
        rhs={2:'ushort(t0)',4:'(t0|(t1<<16))',8:'uint2(t0|(t1<<16),t2|(t3<<16))'}[size]
        if cast:
            rhs=f'as_type<float>({rhs})'
        out(f'{expr}={rhs};')
    out('}')


def memory(g,i,ptr,data):
    index=g.value(ptr)
    kind=_type(i if data is None else data)
    if kind in ('<2 x i32>', '<4 x i32>', '<4 x float>'):
        for j in range(int(kind[1])):
            base=f'({index})+{4*j}L'
            if data is None:
                access(g,base,f'{g.env[i]}[{j}]',4,cast='float' in kind)
            else:
                word=f'as_type<uint>({g.value(data)}[{j}])'
                for k in range(2):
                    access(g,f'{base}+{2*k}L',f'({word}>>{16*k})',2,True)
        return
    if data is None:
        size={'float':4,'i32':4}.get(_type(i))
        require(size,'Unsupported scratch read')
        access(g,index,g.env[i],size,cast=_type(i)=='float')
    else:
        rhs=g.value(data)
        kind=_type(data)
        if kind in ('float','i32'):
            for k in range(2):
                access(g,f'({index})+{2*k}L',f'(as_type<uint>({rhs})>>{16*k})',2,True)
            return
        require(kind in ('<1 x i16>','<1 x i32>','<2 x float>'),'Unsupported scratch store')
        if kind=='<1 x i16>':
            access(g,index,rhs,2,True)
        else:
            for j in range(2 if kind=='<2 x float>' else 1):
                bits=f'as_type<uint>({rhs}[{j}])' if kind=='<2 x float>' else rhs
                for k in range(2):
                    access(g,f'{index}+{4*j+2*k}L',f'({bits}>>{16*k})',2,True)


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
            require(_type(args[0]) in ('<2 x i32>','<2 x float>','<2 x i1>') and index<2)
            out(f'{dst}={g.value(args[0])}[{index}];')
        elif _type(i) in ('<1 x i16>','<1 x i32>'):
            require(index==0)
            out(f'{dst}={g.value(args[1])};')
        else:
            require(_type(i) in ('<2 x float>','<2 x i32>','<2 x i1>') and index<2)
            if args[0].value_kind.name!='poison_value':
                out(f'{dst}={g.value(args[0])};')
            out(f'{dst}[{index}]={g.value(args[1])};')


def intrinsic(g,i,asm,args):
    types=[_type(a) for a in args]
    v=g.value
    out=g.code.append
    if len(g.blocks)>1 and (asm in (_LDM,_TRANS) or asm in _DOT):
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
    elif asm in (_LDM,_TRANS):
        require(g.capacity and types==['i32'] and _type(i)=='{ i32, i32, i32, i32 }')
        # Each eight-lane group supplies the row bases of an 8x8 tile.
        # Each lane receives two adjacent halves per tile, packed in a uint.
        out('{uint row=(lane.x%32u)/4u, col=2u*(lane.x%4u);')
        out('for(uint m=0;m<4;m++){ushort2 pair;')
        out('for(uint j=0;j<2;j++){')
        r,c=('col+j','row') if asm==_TRANS else ('row','col+j')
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
