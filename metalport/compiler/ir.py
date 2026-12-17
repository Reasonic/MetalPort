"""Lower verified LLVM SSA and control flow to checked Metal.

No original identifiers or user expression strings are copied into MSL.
Each global pointer carries a known allocation identity and a dynamic
element offset. PHIs are parallel copies on predecessor edges.
"""
from dataclasses import dataclass
import re
import struct

from ..runtime import Unsupported


def require(ok, message='Unsupported LLVM operation'):
    if not ok:
        raise Unsupported(message)


@dataclass(frozen=True)
class Kernel:
    name: str
    parameters: tuple
    source: str
    blocks: int
    instructions: int
    warps: int | None
    dynamic_limit: int | None
    scratch_words: int = 0
    max_threads: int = 1024
    dimensions: tuple = ()
    packed_sizes: bool = False
    scalar_refs: tuple = ()
    packed_float_inputs: tuple = ()

    def launch(self, grid, block, args, *, full=False, shared_mem=0):
        from .launch import run
        return run(self,grid,block,args,full=full,shared_mem=shared_mem)

    def specialized(self,shared_mem):
        require(type(shared_mem) is int,'Expected an integer shared memory size')
        if self.dynamic_limit is None:
            require(shared_mem==0,'Kernel has no dynamic storage')
            return self.source
        require(0<shared_mem<=self.dynamic_limit and shared_mem%4==0,
                'Invalid dynamic shared memory size')
        return f'#define MP_SHARED_SIZE {shared_mem//4}u\n'+self.source

    def compile(self, *, shared_mem=0):
        from .launch import shader
        shader(self.specialized(shared_mem))


_TYPES={'double':'float2','i8':'uchar','{ i32, i1 }':'uint2','half':'half','bfloat':'bfloat','i16':'ushort','i1':'bool','i32':'uint','i64':'ulong','float':'float','ptr':'long','ptr addrspace(1)':'long'}
_SIGN={'i8':'char','i16':'short','i32':'int','i64':'long'}
_BINARY={'add':'+','sub':'-','mul':'*','and':'&','or':'|','xor':'^',
         'fadd':'+','fsub':'-','fmul':'*','fdiv':'/'}
_TEST={'eq':'==','ne':'!=','gt':'>','ge':'>=','lt':'<','le':'<='}
_BUILTIN={'tid':'lane','ctaid':'group_id','ntid':'size','nctaid':'groups'}
_MATH={'floor':'floor','ceil':'ceil','trunc':'trunc','round':'round','nearbyint':'rint','rint':'rint','pow':'precise::pow','log10':'precise::log10','tanh':'precise::tanh','sqrt':'precise::sqrt','sin':'precise::sin','cos':'precise::cos',
       'exp':'precise::exp','exp2':'precise::exp2','log':'precise::log','log2':'precise::log2',
       'fabs':'abs','fma':'fma','minnum':'fmin','maxnum':'fmax'}

# These are semantic memory intrinsics used by the pinned Triton backend.
# Inline assembly is never passed through to the Metal compiler.
_LD=r'ptr asm sideeffect "mov.u32 $0, $1;\0A\09@$3 ld.global.b32 { $0 }, [ $2 + 0 ];", "=r,r,l,b"'
_ST=r'ptr asm sideeffect "@$2 st.global.b32 [ $1 + 0 ], { $0 };", "r,l,b"'


_ZERO_LD=r'ptr asm sideeffect "mov.u32 $0, 0x0;\0A\09@$2 ld.global.b32 { $0 }, [ $1 + 0 ];", "=r,l,b"'
_POLICY=r'ptr asm sideeffect "mov.u64 $0, 0x0;\0A\09createpolicy.fractional.L2::evict_last.b64 $0, 1.0;", "=l"'
_HINT_LD=r'ptr asm sideeffect "mov.u32 $0, 0x0;\0A\09@$3 ld.global.L1::evict_last.L2::cache_hint.b32 { $0 }, [ $1 + 0 ], $2;", "=r,l,l,b"'

def _memory_forms(template):
    return {template.replace('32',str(width)).replace('r,',reg+','):f'i{width}'
            for width,reg in ((16,'c'),(32,'r'),(64,'l'))}


_ZERO_LOADS=_memory_forms(_ZERO_LD)
_LOADS=_memory_forms(_LD)
_STORES=_memory_forms(_ST)
_SMALL=('half','bfloat','i16')


def _type(v):
    return str(v.type)


class _Emitter:
    def __init__(self,fn,warps,capacity):
        self.layouts={s.name:tuple(map(str,s.elements)) for s in fn.module.struct_types
                      if not s.is_opaque_struct}
        self.warps=warps
        self.args=list(fn.arguments)
        if warps:
            require(len(self.args)>2 and all(str(a.type)=='ptr addrspace(1)' and not any(
                a==v for b in fn.blocks for i in b.instructions for v in i.operands)
                for a in self.args[-2:]),'Triton scratch arguments must be unused')
            self.args=self.args[:-2]
        self.blocks=list(fn.blocks)
        self.ops=[i for b in self.blocks for i in b.instructions]
        require(0<len(self.blocks)<=192 and len(self.ops)<=2304 and 1<=len(self.args)<=64,
                'Kernel exceeds compiler resource bounds')
        self.wide=any(_type(i)=='double' or any(_type(a)=='double' for a in i.operands) for i in self.ops)
        if self.wide:
            from .wide import validate, direct_comparisons
            # Preserve full-range ordered comparisons (including
            # infinities) in kernels without mixed wide arithmetic.
            mixed=any(_type(op)=='double' and op.opcode not in ('fpext','phi','select')
                      for op in self.ops)
            self.direct=direct_comparisons(self.ops) if mixed else set()
            self.ordered = validate(self.ops,self.direct)
        self.labels={b:i for i,b in enumerate(self.blocks)}
        self.env={}
        self.ptr={}
        self.access={}
        self.reductions={}
        self.float_pairs=set()
        self.policies=set()
        self.dimensions={}
        from .shared import regions, words
        self.shared={}
        for j,(spec,aliases) in enumerate(regions(fn,self.ops),len(self.args)):
            self.shared[j]=spec
            for ptr,offset in aliases.items():
                self.ptr[ptr]=j
                self.env[ptr]=f'{offset}L'
        self.storage=[words(s) for s in self.shared.values()]
        # A CUDA bounds guard can return before any communication. Keep
        # such lanes at the physical Metal barriers, with no further work.
        # Exclude warp operations, whose active masks would be affected.
        self.guard_exit=(bool(self.shared) or any(
            op.opcode=='call' and '@llvm.nvvm.barrier' in str(op) for op in self.ops)) and not warps and not any(
            re.search(r'@(?:mp_shuffle_|__activemask|__ballot_sync|__any_sync|__all_sync|llvm\.nvvm\.(?:shfl|vote))',str(op))
            for op in self.ops if op.opcode=='call')
        self.continuation=len(self.blocks)
        self.phis={}
        self.code=[]
        self.signature=[]
        self.declarations=[]
        require(type(capacity) is int and capacity>=0)
        self.capacity=capacity
        from . import tile
        if capacity:
            tile.configure(self,capacity)
        from . import vectors
        self.types={**_TYPES,**tile.TYPES,**vectors.TYPES} if warps else _TYPES
        for j,a in enumerate(self.args):
            t=_type(a)
            if a.type.is_pointer:
                require(t in ('ptr','ptr addrspace(1)'))
                self.ptr[a]=j
                self.env[a]='0L'
            else:
                require(t in ('float','i1','i8','i16','i32','i64'),'Expected FP32, bool, byte, short, int32 or int64 scalar')
                self.env[a]=f'a{j}' if t=='float' else f'{_TYPES[t]}(a{j})'
        for j,i in enumerate(self.ops):
            t=_type(i)
            if t!='void':
                require(t in self.types,'Unsupported LLVM type '+t)
                self.env[i]=f'r{j}'
                initial='{}' if t in vectors.TYPES else '0'
                self.declarations.append(f'{self.types[t]} r{j}={initial};')
            if i.opcode=='phi':
                for pred,v in zip(i.incoming_blocks,i.operands):
                    self.phis.setdefault((pred,i.block),[]).append((i,v))
        # An undef loop seed may be carried through other phis. Track
        # validity in parallel and fail if a real operation consumes it.
        self.unknown=set()
        phis=[op for op in self.ops if op.opcode=='phi']
        while True:
            more={op for op in phis if any(v.value_kind.name=='undef_value'
                                          or v in self.unknown for v in op.operands)}
            if more==self.unknown:
                break
            self.unknown=more
        for op in phis:
            if op in self.unknown:
                require(not warps and _type(op) in ('float','i1','i32','i64'))
                self.declarations.append(f'bool valid_{self.env[op]}=false;')
        # A direct load from a phi may select cached shared data or a
        # global tail. Keep the predecessor's allocation ID alongside
        # the offset. Never merge address spaces or permit a mixed store.
        self.load_choices={}
        self.offset_choices={}
        # Solve pointer provenance to a fixed point, including backedges.
        self.private={}
        self.allocas=set()
        self.constants=set()
        # Embed immutable, literal integer tables only. LLVM module
        # globals representing pointers or mutable state stay unsupported.
        refs={a for i in self.ops for a in i.operands if a.value_kind.name=='global_variable'}
        for v in fn.module.global_variables:
            if v not in refs:
                continue
            match=re.fullmatch(r'\[(\d+) x (?:\[(\d+) x )?(i32|i64)\]\]?',str(v.global_value_type))
            if not match or not re.search(r' = private (?:unnamed_addr )?constant ',str(v)):
                continue
            n=int(match[1])*int(match[2] or 1)
            kind=match[3]
            literals=re.findall(r'\b'+kind+r' (-?\d+)(?=,|\])',str(v))
            require(0<n<=512 and len(literals)==n and
                    n+sum(t[0] for t in self.private.values())<=1024,'Invalid constant array')
            slot=len(self.args)+len(self.shared)+len(self.private)
            self.ptr[v]=slot
            self.env[v]='0L'
            self.private[slot]=(n,kind)
            self.constants.add(slot)
            mask=(1<<int(kind[1:]))-1
            values=','.join(str(int(t)&mask)+('ul' if kind=='i64' else 'u') for t in literals)
            self.declarations.append(f'const {_TYPES[kind]} local{slot}[{n}]={{{values}}};')
        deps={}
        for i in self.ops:
            if i.type.is_pointer:
                xs=list(i.operands)
                if i.opcode=='alloca':
                    spec=re.search(r'alloca \[(\d+) x (float|i32|i64|i8)\],',str(i))
                    require(not warps and i.block==self.blocks[0] and spec and len(xs)==1 and xs[0].is_constant
                            and xs[0].get_constant_value()==1,'Expected static local array')
                    n=int(spec[1])
                    require(n>0 and n*(2 if spec[2]=='i64' else 1)+sum(a*(2 if k=='i64' else 1) for a,k in self.private.values())<=4096,'Local array limit')
                    slot=len(self.args)+len(self.shared)+len(self.private)
                    self.private[slot]=(n,spec[2])
                    self.allocas.add(i)
                    self.ptr[i]=slot
                    self.declarations.append(f'{_TYPES[spec[2]]} local{slot}[{n}]; bool known{slot}[{n}]={{}};')
                    continue
                require(i.opcode in ('getelementptr','phi','select'),'Unknown pointer origin')
                deps[i]=xs[:1] if i.opcode=='getelementptr' else xs[1:] if i.opcode=='select' else xs
        for _ in range(len(deps)+1):
            before=len(self.ptr)
            for i,src in deps.items():
                bases={self.ptr[v] for v in src if v in self.ptr}
                if len(bases)>1:
                    if (not warps and i.opcode=='select' and len(src)==2
                            and all(0<=s<len(self.args) for s in bases)
                            and all(use.opcode=='load' or
                                    (use.opcode=='getelementptr' and next(iter(use.operands))==i
                                     and all(b'readonly' in self.args[s].attributes for s in bases)
                                     and all(user.opcode=='load' for user in self.ops if use in user.operands))
                                    for use in self.ops if i in use.operands)):
                        self.ptr[i]=self.ptr[src[0]]
                        self.load_choices[i]=tuple(self.ptr[v] for v in src)
                        continue
                    require(not warps and i.opcode=='phi' and len(src)==2
                            and len(bases & self.shared.keys())==1
                            and all(s in self.shared or 0<=s<len(self.args) for s in bases)
                            and all(use.opcode=='load' for use in self.ops if i in use.operands),
                            'Pointer can cross allocations')
                    cached,=bases & self.shared.keys()
                    other,=bases-{cached}
                    self.ptr[i]=cached
                    self.load_choices[i]=(cached,other)
                    continue
                if bases:
                    self.ptr[i]=next(iter(bases))
            if len(self.ptr)==before:
                break
        require(all(i in self.ptr and all(v in self.ptr for v in xs) for i,xs in deps.items()),
                'Unresolved pointer origin')

        # Mixed global buffers allow shared reads or a private writer. Claim
        # each address before reading or writing the staged allocation.
        reads={self.ptr.get(list(i.operands)[0]) for i in self.ops if i.opcode=='load'}
        writes={self.ptr.get(list(i.operands)[-1]) for i in self.ops if i.opcode=='store'}
        if warps:
            from .tile import _STORES as plain_stores, _LOADS as plain_loads
            for inst in self.ops:
                if inst.opcode!='call':
                    continue
                *args,callee=inst.operands
                if callee.value_kind.name!='inline_asm':
                    continue
                asm=str(callee)
                if asm in _STORES or asm in plain_stores:
                    require(len(args)>=2,'Missing Triton store operands')
                    writes.add(self.ptr.get(args[1]))
                elif asm in _LOADS or asm in _ZERO_LOADS or asm==_HINT_LD or asm in plain_loads:
                    require(len(args)>=(2 if asm in _LOADS else 1),'Missing Triton load operands')
                    reads.add(self.ptr.get(args[1 if asm in _LOADS else 0]))
        # Carry a selected allocation through a common index. Only
        # read-only uses of the resulting address were admitted above.
        for op,src in deps.items():
            if op.opcode=='getelementptr' and src[0] in self.load_choices:
                self.offset_choices[op]=src[0]
                reads.update(self.load_choices[src[0]])
        for phi,(_,slot) in self.load_choices.items():
            if phi.opcode=='select':
                reads.add(slot)
            else:
                require(slot not in writes,'Mixed load requires a read-only source')
            self.declarations.append(f'bool cached_{self.env[phi]}=false;')
        atomics={self.ptr.get(next(iter(i.operands))) for i in self.ops
                 if i.opcode in ('atomicrmw','cmpxchg')}
        self.byte_outputs={self.ptr.get(list(op.operands)[1]) for op in self.ops
                           if op.opcode=='store' and _type(next(iter(op.operands)))=='i8'}
        self.atomic_reads=(reads & atomics)-writes-self.shared.keys()-{None,-1}
        self.mixed=(reads & writes)-self.shared.keys()-self.private.keys()-{None,-1}

    def value(self,v):
        require(v not in self.policies,'Opaque cache policy used as data')
        if v in self.env:
            return self.env[v]
        kind=v.value_kind.name
        if self.warps and _type(v).startswith("<"):
            from . import vectors
            if _type(v) in vectors.TYPES:
                return vectors.constant(v)
        if self.warps and _type(v)=='<2 x float>' and v.is_constant:
            if str(v).endswith(' zeroinitializer'):
                return 'float2(0.f)'
            m=re.fullmatch(r'<2 x float> splat \(float (0x[0-9A-Fa-f]{16}|[-+]?\d+\.\d+e[+-]\d+)\)',str(v))
            require(m,'Expected float pair splat')
            value=struct.unpack('>d',bytes.fromhex(m[1][2:]))[0] if m[1].startswith('0x') else float(m[1])
            bits=struct.unpack('<I',struct.pack('<f',value))[0]
            return f'float2(as_type<float>({bits}u))'
        if self.warps and _type(v)=='<2 x i32>' and v.is_constant:
            pair=re.fullmatch(r'<2 x i32> <i32 (-?\d+), i32 (-?\d+)>',str(v))
            splat=re.fullmatch(r'<2 x i32> splat \(i32 (-?\d+)\)',str(v))
            require(pair or splat,'Unsupported integer vector constant')
            return 'uint2('+','.join(f'{int(i)&0xffffffff}u' for i in (pair or splat).groups())+')'
        if kind=='constant_int':
            n=v.get_constant_value()
            return str(n)+{'i8':'u','i16':'u','i32':'u','i64':'ul','i1':''}[_type(v)]
        if kind=='constant_fp' and _type(v)=='double':
            from .wide import constant
            return constant(v.get_constant_value(),self.ordered)
        if kind=='constant_fp' and _type(v)=='half':
            n=struct.unpack('<H',struct.pack('<e',v.get_constant_value()))[0]
            return f'as_type<half>(ushort({n}u))'
        if kind=='constant_fp' and _type(v)=='float':
            n=struct.unpack('<I',struct.pack('<f',v.get_constant_value()))[0]
            return f'as_type<float>({n}u)'
        raise Unsupported('Unsupported operand '+kind)

    def edge(self,src,dst):
        moves=self.phis.get((src,dst),())
        self.code.append('{')
        for n,(i,v) in enumerate(moves):
            undefined=v.value_kind.name=='undef_value'
            value='0' if undefined else self.value(v)
            self.code.append(f'{self.types[_type(i)]} p{n}={value};')
            if i in self.unknown:
                valid=f'valid_{self.env[v]}' if v in self.unknown else str(int(not undefined))
                self.code.append(f'bool ok{n}={valid};')
        for n,(i,v) in enumerate(moves):
            self.code.append(f'{self.env[i]}=p{n};')
            if i in self.unknown:
                self.code.append(f'valid_{self.env[i]}=ok{n};')
            if i in self.load_choices:
                cached=self.ptr[v]==self.load_choices[i][0]
                self.code.append(f'cached_{self.env[i]}={int(cached)};')
        self.code.append(f'pc={self.labels[dst]}; continue; }}')

    def memory(self,i,ptr,data=None,*,mask=None,other=None,zero=False,source=None,zero_byte=None):
        choice=self.offset_choices.get(ptr,ptr)
        if source is None and choice in self.load_choices:
            require(data is None and mask is None and not zero)
            a,b=self.load_choices[choice]
            self.code.append(f'if(cached_{self.env[choice]})'+'{')
            self.memory(i,ptr,source=a)
            self.code.append('}else{')
            self.memory(i,ptr,source=b)
            self.code.append('}')
            return
        require(source is not None or ptr in self.ptr,'Unresolved memory address')
        slot=self.ptr[ptr] if source is None else source
        if slot==-1:
            from . import tile
            require(self.capacity and mask is None)
            return tile.memory(self,i,ptr,data)
        write=data is not None
        dtype='i8' if zero_byte is not None else _type(data if write else i)
        require(dtype in ('float','i32','i64','i8',*_SMALL),'Unsupported memory type')
        if slot in self.private:
            n,kind=self.private[slot]
            require(mask is None and kind==dtype,'Private array type mismatch')
            idx=self.value(ptr)
            self.code.append(f'if(ulong({idx})>={n}ul)'+'{fail(1u);return;}')
            if slot in self.constants:
                require(not write,'Cannot modify constant memory')
                self.code.append(f'{self.env[i]}=local{slot}[{idx}];')
            elif write:
                self.code.append(f'local{slot}[{idx}]={_TYPES[dtype]}({self.value(data)});known{slot}[{idx}]=true;')
            else:
                self.code.append(f'if(!known{slot}[{idx}])'+'{fail(1u);return;}')
                self.code.append(f'{self.env[i]}=local{slot}[{idx}];')
            return
        if slot in self.shared:
            from .shared import access
            n,kind=self.shared[slot]
            # Dynamic shared memory is byte-addressed. Both supported
            # 32-bit views preserve their bits through the same uint cells.
            if kind=='float' and dtype=='i64':
                # A packed two-word copy through an extern byte array.
                idx=self.value(ptr)
                bound=f'{n}ul' if n else 'MP_SHARED_SIZE'
                self.code.append(f'if(ulong({idx})>={bound} || ulong({idx})%2ul)'+'{fail(1u);return;}')
                self.code.append('{uint lo,hi;')
                for j,name in enumerate(('lo','hi')):
                    word=f'uint(({self.value(data)})>>{32*j})' if write else name
                    self.code.extend(access(slot,f'(ulong({idx})+{j}ul)',word,'uint',write,n))
                if not write:
                    self.code.append(f'{self.env[i]}=ulong(lo)|(ulong(hi)<<32);')
                self.code.append('}')
                return
            require((kind==dtype or (not n and {kind,dtype}=={'i32','float'})) and mask is None)
            value=self.value(data) if write else self.env[i]
            self.code.extend(access(slot,self.value(ptr),value,_TYPES[dtype],write,n))
            return
        if slot in self.atomic_reads:
            # Plain reads of a reduction result can only observe a
            # block-wide barrier on a single threadgroup. Never assume
            # CUDA __syncthreads() can complete a multi-block reduction.
            require(not write and mask is None and dtype in ('float','i32') and not self.warps)
            require(any(op.opcode=='call' and list(op.operands)[-1].name in
                        ('llvm.nvvm.barrier.cta.sync.aligned.all','llvm.nvvm.barrier0')
                        for op in self.ops),'Atomic result read requires a block barrier')
            spec=('atomic',dtype)
            require(self.access.setdefault(slot,spec)==spec,'Incompatible atomic load')
            offset=self.value(ptr)
            self.code.extend(['{',f'ulong pos=ulong({offset})/4ul;',
                f'if(phase<=1u || any(groups!=uint3(1u)) || ulong({offset})%4ul || pos>=ulong(n{slot}))'+'{fail(1u);return;}',
                f'{self.env[i]}={_TYPES[dtype]}(atomic_load_explicit(b{slot}+pos,memory_order_relaxed));','}'])
            return
        kind='inout' if slot in self.mixed else 'write' if write else 'read'
        abi=dtype if dtype=='i64' or mask is None and not zero and dtype!='i16' else ('half' if dtype=='i16' else 'float')
        if slot in self.access:
            require(self.access[slot]==(kind,abi),'Mixed access or conflicting element types')
        self.access[slot]=(kind,abi)
        size=8 if dtype=='i64' else 1 if dtype=='i8' else 2 if dtype in _SMALL else 4
        bits={1:'uchar',2:'ushort',4:'uint',8:'ulong'}[size]
        offset=self.value(ptr)
        if zero_byte is not None:
            offset=f'(ulong({offset})+{zero_byte}ul)'
        idx=f'(ulong({offset})/{size}ul)'
        emit=self.code.append
        if mask is not None:
            emit(f'if({self.value(mask)})'+'{')
        emit(f'if(ulong({offset})%{size}ul || {idx}>=ulong(n{slot}))'+'{fail(1u); return;}')
        if write or kind=='inout':
            emit('{uint owner=1u+lane.x+size.x*(lane.y+size.y*(lane.z+size.z*(group_id.x+groups.x*(group_id.y+groups.y*group_id.z))));')
            if kind=='inout':
                # For a fresh host output prove both initialization and
                # exclusive block ownership. After a real block barrier a
                # different lane in that block may consume the result.
                emit(f'#ifdef MP_FRESH_{slot}')
                emit('uint group=1u+group_id.x+groups.x*(group_id.y+groups.y*group_id.z);')
                emit(f'uint prior_group=atomic_fetch_max_explicit(&seen{slot}[{idx}],group,memory_order_relaxed);')
                emit('if(prior_group && prior_group!=group){fail(2u);return;}')
                emit(f'device atomic_uint *stamp=&seen{slot}[n{slot}+{idx}];')
                emit('uint lane_tag=lane.x+size.x*(lane.y+size.y*lane.z);')
                emit('uint base=phase*4096u, tag=base+lane_tag;')
                if write:
                    emit('uint prior=atomic_fetch_max_explicit(stamp,tag+2048u,memory_order_relaxed);')
                    emit('if(prior>=base && prior!=tag && prior!=tag+2048u){fail(2u);return;}')
                else:
                    emit('uint prior=atomic_fetch_max_explicit(stamp,tag,memory_order_relaxed);')
                    emit('if(!prior){fail(256u);return;}')
                    emit('if(prior>=base+2048u && prior!=tag+2048u){fail(2u);return;}')
                    emit('if(prior>=base && prior<base+1024u && prior!=tag){')
                    emit('uint shared_read=atomic_fetch_max_explicit(stamp,base+1024u,memory_order_relaxed);')
                    emit('if(shared_read>=base+2048u){fail(2u);return;}}')
                emit('}')
                emit('#else')
                # A shared read is safe until any lane writes this element.
                # The high bits distinguish shared readers and a private writer.
                emit(f'device atomic_uint *stamp=&seen{slot}[{idx}];')
                emit('uint prev=atomic_load_explicit(stamp,memory_order_relaxed);')
                emit('for(uint attempt=0;;++attempt){')
                emit('if(attempt>=4096u){fail(8u);return;}')
                if write:
                    emit('if(prev && (prev&0x7fffffffu)!=owner){fail(2u);return;}')
                    emit('uint claim=owner|0x80000000u;')
                else:
                    emit('if((prev&0x80000000u) && (prev&0x7fffffffu)!=owner){fail(2u);return;}')
                    emit('uint claim=!prev ? owner : (prev&0x7fffffffu)==owner ? prev : 0x40000000u;')
                emit('if(claim==prev || atomic_compare_exchange_weak_explicit(stamp,&prev,claim,memory_order_relaxed,memory_order_relaxed))break;}}')
                emit('#endif')
            else:
                emit(f'uint prev=atomic_fetch_max_explicit(&seen{slot}[{idx}],owner,memory_order_relaxed);')
                emit('if(prev && prev!=owner){fail(2u); return;}}')
        # Temporary int buffers have a second plane of initialization
        # bits. Keep normal kernel signatures and memory traffic unchanged.
        if dtype=='i32':
            emit(f'#ifdef MP_TEMP_{slot}')
            if write:
                emit(f'b{slot}[n{slot}+{idx}]=1u;')
            else:
                emit(f'if(!b{slot}[n{slot}+{idx}])'+'{fail(256u); return;}')
            emit('#endif')
        if write and dtype in ('i8','i16'):
            emit(f'b{slot}[{idx}]={bits}({self.value(data)});')
        elif write:
            emit(f'b{slot}[{idx}]=as_type<{bits}>({self.value(data)});')
        else:
            emit(f'{self.env[i]}=as_type<{_TYPES[dtype]}>(b{slot}[{idx}]);')
        if mask is not None:
            emit('}')
            if not write:
                emit(f'else {self.env[i]}={"0u" if zero else self.value(other)};')

    def atomic(self,i,ptr,data,compare=None):
        slot=self.ptr[ptr]
        require(slot not in self.private,'Local atomics are unsupported')
        dtype=_type(i)
        match=re.search(r'atomicrmw (add|fadd|max|min|umax|umin|xchg|and|or|xor) ptr ',str(i))
        if dtype=='i64':
            if slot in self.shared:
                from .shared import atomic
                n,kind=self.shared[slot]
                require(n and kind=='i64' and match and match[1]=='xor'
                        and ' monotonic,' in str(i) and not any(i in x.operands for x in self.ops),
                        'Expected a write-only shared XOR')
                offset=self.value(ptr)
                self.code.append(f'if(ulong({offset})>={n}ul)'+'{fail(1u);return;}')
                self.code.append('{uint discarded;')
                for j in (0,1):
                    self.code.extend(atomic(slot,f'(2ul*ulong({offset})+{j}ul)',
                        f'uint(({self.value(data)})>>{32*j})','discarded','xor',n*2))
                self.code.append('}')
                return
            if (match and match[1]=='add' and ' monotonic,' in str(i)
                    and data.is_constant and data.get_constant_value()==1 and 0<=slot<len(self.args)
                    and any(i in x.operands for x in self.ops)):
                # Reservation counters need a unique old value. Only the
                # low word changes on successful launches. On wrap reject
                # and discard every staged destination, including tickets.
                require(self.reductions.setdefault(slot,'ticket')=='ticket'
                        and self.access.setdefault(slot,('atomic','i64'))==('atomic','i64'),
                        'Mixed 64-bit counter operations')
                off=self.value(ptr)
                self.code.extend(['{',f'ulong pos=ulong({off})/8ul;',
                    f'if(ulong({off})%8ul || pos>=ulong(n{slot}))'+'{fail(1u);return;}',
                    f'device atomic_uint* words=b{slot}+2ul*pos;',
                    'uint lo=atomic_fetch_add_explicit(words,1u,memory_order_relaxed);',
                    'if(lo==0xffffffffu){fail(4u);return;}',
                    'uint hi=atomic_load_explicit(words+1,memory_order_relaxed);',
                    f'{self.env[i]}=(ulong(hi)<<32)|lo;', '}'])
                return
            # A pure reduction never observes the intermediate value. Split a
            # 64-bit update into low/high atomics, propagating the carry once.
            require(match and match[1] in ('add','xor') and ' monotonic,' in str(i)
                    and 0<=slot<len(self.args) and not any(i in x.operands for x in self.ops)
                    and self.reductions.setdefault(slot,match[1])==match[1]
                    and self.access.setdefault(slot,('atomic','i64'))==('atomic','i64'),
                    'Expected a write-only 64-bit reduction')
            off=self.value(ptr)
            value=self.value(data)
            self.code.extend(['{',f'ulong pos=ulong({off})/8ul;',
                f'if(ulong({off})%8ul || pos>=ulong(n{slot}))'+'{fail(1u);return;}',
                f'device atomic_uint* words=b{slot}+2ul*pos;',
                f'uint lo=uint({value}), hi=uint(({value})>>32);',
                f'uint old=atomic_fetch_{match[1]}_explicit(words,lo,memory_order_relaxed);'])
            if match[1]=='add':
                self.code.append('hi+=uint(old+lo<old);')
            self.code.extend([f'atomic_fetch_{match[1]}_explicit(words+1,hi,memory_order_relaxed);','}'])
            return
        if compare is not None:
            require(dtype=='{ i32, i1 }' and 'cmpxchg ptr ' in str(i)
                    and ' monotonic monotonic,' in str(i),'Expected a strong relaxed int32 CAS')
            dtype='i32'
            method='cas'
        else:
            require(match and ' monotonic,' in str(i)
                    and dtype in (('float','half') if match[1]=='fadd' else ('i32',)),
                    'Expected relaxed scalar atomics')
            method=match[1]
        if slot in self.shared:
            from .shared import atomic
            n,kind=self.shared[slot]
            require(kind==dtype,'Shared atomic type mismatch')
            self.code.extend(atomic(slot,self.value(ptr),self.value(data),self.env[i],method,n,compare))
            return
        spec=('atomic',dtype)
        require(self.access.setdefault(slot,spec)==spec,'Mixed atomic and plain accesses')
        offset=self.value(ptr)
        value=self.value(data)
        if dtype=='half':
            # Compare and swap the aligned word, preserving its other lane.
            # Re-read both halves on every failed attempt. The returned
            # value is the old half from the successful update.
            self.code.extend([
                '{',
                f'ulong pos=ulong({offset})/2ul;',
                f'if(ulong({offset})%2ul || pos>=ulong(n{slot}))'+'{fail(1u); return;}',
                f'device atomic_uint* cell=b{slot}+(pos>>1);',
                'uint lane16=uint(pos&1ul);',
                'uint prior=atomic_load_explicit(cell,memory_order_relaxed);',
                'for(uint retry=0;;++retry){',
                'if(retry>=65536u){fail(8u);return;}',
                'half2 pair=as_type<half2>(prior);',
                f'{self.env[i]}=pair[lane16];',
                f'pair[lane16]+=half({value});',
                'if(atomic_compare_exchange_weak_explicit(cell,&prior,as_type<uint>(pair),memory_order_relaxed,memory_order_relaxed))break;',
                '}}'])
            return
        idx=f'(ulong({offset})/4ul)'
        self.code.append(f'if(ulong({offset})%4ul || {idx}>=ulong(n{slot}))'+'{fail(1u); return;}')
        if method=='cas':
            from .shared import compare_exchange
            self.code.append('{')
            self.code.extend(compare_exchange(self.env[i],compare,value,f'b{slot}+{idx}',True))
            self.code.append('}')
            return
        if method in ('umin','umax'):
            self.code.append(f'{self.env[i]}=atomic_fetch_{method[1:]}_explicit(reinterpret_cast<device atomic_uint*>(b{slot})+{idx},uint({value}),memory_order_relaxed);')
            return
        op={'add':'fetch_add','fadd':'fetch_add','max':'fetch_max','min':'fetch_min','xchg':'exchange',
            'and':'fetch_and','or':'fetch_or','xor':'fetch_xor'}[match[1]]
        if dtype=='i32':
            value=f'int({value})'
        self.code.append(f'{self.env[i]}=atomic_{op}_explicit(b{slot}+{idx},{value},memory_order_relaxed);')

    def call(self,i,args):
        callee=args.pop()
        if callee.value_kind.name=='inline_asm':
            from . import tile
            if self.warps and tile.intrinsic(self,i,str(callee),args):
                return
            asm=str(callee)
            if self.warps and asm==_POLICY:
                require(not args and _type(i)=='i64')
                self.policies.add(i)
                return
            if asm=='ptr asm "cvt.f32.f16 $0, $1;", "=f,h"':
                require(len(args)==1 and _type(i)=='float' and _type(args[0])=='i16')
                return f'float(as_type<half>(ushort({self.value(args[0])})))'
            require(self.warps,'Unsupported assembly')
            if asm=='ptr asm "rcp.approx.ftz.f32 $0,$1;", "=f,f"':
                require(len(args)==1 and _type(i)==_type(args[0])=='float')
                x=self.value(args[0])
                # Preserve signed zero on both sides of the FTZ reciprocal.
                self.code.append(f'float {self.env[i]}_x=abs({x})<FLT_MIN ? copysign(0.f,{x}) : {x};')
                self.code.append(f'float {self.env[i]}_r=1.f/{self.env[i]}_x;')
                r=self.env[i]+'_r'
                return f'(abs({r})<FLT_MIN ? copysign(0.f,{r}) : {r})'
            if asm in _ZERO_LOADS or asm==_HINT_LD:
                require(_type(i)==_ZERO_LOADS.get(asm,'i32') and len(args)==(3 if asm==_HINT_LD else 2))
                if asm==_HINT_LD:
                    require(args[1] in self.policies,'Unknown cache policy')
                require(_type(args[-1])=='i1' and _type(args[0])=='ptr addrspace(1)')
                return self.memory(i,args[0],mask=args[-1],zero=True)
            require(len(args)==3,'Unsupported assembly')
            data,ptr,mask=args
            require(_type(mask)=='i1' and _type(ptr)=='ptr addrspace(1)')
            if asm in _LOADS:
                require(_type(i)==_type(data)==_LOADS[asm])
                self.memory(i,ptr,mask=mask,other=data)
            elif asm in _STORES:
                require(_type(i)=='void' and _type(data)==_STORES[asm])
                self.memory(i,ptr,data,mask=mask)
            else:
                raise Unsupported('No lowering for this Triton memory operation')
            return
        require(callee.value_kind.name=='function','Indirect call')
        fn=callee.name
        if fn=='mp_assert':
            require(len(args)==1 and _type(args[0])=='i32')
            self.code.append(f'if(!({self.value(args[0])}))'+'{fail(512u);return;}')
            return
        if fn=='mp_syncwarp':
            # A full warp in a single-warp block can reuse the checked
            # block rendezvous, including shared-memory phase changes.
            require(len(args)==1 and args[0].is_constant and args[0].get_constant_value()==0xffffffff)
            self.code.append('if(size.x*size.y*size.z!=32u){fail(64u);return;}')
            self.barrier()
            return
        if fn in ('mp_sinpi','mp_cospi'):
            require(len(args)==1 and _type(i)==_type(args[0])=='float')
            return f'{fn[3:]}({self.value(args[0])})'
        if fn=='fmodf':
            require(len(args)==2 and _type(i)=='float' and all(_type(a)=='float' for a in args))
            return f'fmod({self.value(args[0])},{self.value(args[1])})'
        if fn in ('atan2f','atanf','tanf','asinf','acosf'):
            require(len(args)==(2 if fn=='atan2f' else 1) and _type(i)=='float' and all(_type(a)=='float' for a in args))
            return 'precise::'+fn[:-1]+'('+','.join(map(self.value,args))+')'
        if fn=='llvm.abs.i64':
            require(len(args)==2 and _type(args[0])==_type(i)=='i64' and args[1].is_constant)
            x=self.value(args[0])
            if args[1].get_constant_value():
                self.code.append(f'if({x}==0x8000000000000000ul)'+'{fail(4u);return;}')
            return f'(long({x})<0 ? 0ul-{x} : {x})'
        if fn=='llvm.abs.i32':
            require(len(args)==2 and _type(args[0])==_type(i)=='i32' and args[1].is_constant)
            x=self.value(args[0])
            if args[1].get_constant_value():
                self.code.append(f'if({x}==0x80000000u)'+'{fail(4u);return;}')
            return f'(int({x})<0 ? 0u-{x} : {x})'
        if fn=='mp_dimension':
            require(len(args)==4 and _type(i)=='i32' and args[0] in self.args
                    and all(_type(a)=='i32' and a.is_constant for a in args[1:]),
                    'Expected a constant accessor axis')
            slot=self.args.index(args[0])
            rank,axis,stride=[a.get_constant_value() for a in args[1:]]
            require(1<=rank<=8 and 0<=axis<rank and stride in (0,1)
                    and self.dimensions.setdefault(slot,rank)==rank,'Invalid tensor dimension')
            return f'uint(mp_layout[{slot*16+stride*8+axis}])'
        if fn in ('scalbnf','llvm.ldexp.f32.i32'):
            require(len(args)==2 and _type(i)==_type(args[0])=='float' and _type(args[1])=='i32')
            return f'ldexp({self.value(args[0])},as_type<int>({self.value(args[1])}))'
        if fn in ('erff','log1pf'):
            require(len(args)==1 and _type(i)==_type(args[0])=='float')
            x=self.value(args[0])
            if fn=='log1pf':
                # Compensate for rounding in 1+x, including tiny values.
                self.code.extend(['{',f'float v={x}, u=1.f+v;',
                    f'{self.env[i]}=(u==1.f || isinf(v) && v>0.f) ? v : precise::log(u)*(v/(u-1.f));'+'}'])
                return
            # Abramowitz & Stegun 7.1.26, maximum absolute error 1.5e-7.
            self.code.extend(['{', f'float v=abs({x}), t=1.f/(1.f+0.3275911f*v);',
                'float poly=(((((1.061405429f*t-1.453152027f)*t)+1.421413741f)*t-0.284496736f)*t+0.254829592f)*t;',
                f'{self.env[i]}=copysign(1.f-poly*precise::exp(-v*v),{x});'+'}'])
            return
        if fn=='llvm.nvvm.bar.warp.sync':
            require(self.warps==1 and len(args)==1 and args[0].get_constant_value()==0xffffffff)
            fn='llvm.nvvm.barrier0'
            args=[]
        if fn in ('llvm.nvvm.barrier.cta.sync.aligned.all','llvm.nvvm.barrier0'):
            require(not args or len(args)==1 and self.value(args[0])=='0u')
            self.barrier()
            return
        if fn in ('llvm.nvvm.saturate.f','llvm.nvvm.saturate.ftz.f'):
            require(len(args)==1 and _type(args[0])==_type(i)=='float')
            x=self.value(args[0])
            if '.ftz.' in fn:
                x=f'mp_flush({x})'
            return f'(isnan({x}) ? 0.f : clamp({x},0.f,1.f))'
        if fn in ('llvm.nvvm.fma.rm.f','llvm.nvvm.fma.rm.ftz.f'):
            # In [2^23,2^24) FP32 spacing is one. For a saturated input
            # and a positive integer scale, shifting its exact significand
            # product computes the downward-rounded FMA without contraction.
            require(len(args)==3 and all(_type(a)=='float' for a in args) and _type(i)=='float')
            require(all(a.value_kind.name=='constant_fp' for a in args[1:]))
            scale,bias=(a.get_constant_value() for a in args[1:])
            require(0<scale<=65535 and scale.is_integer() and 2**23<=bias and bias+scale<2**24,
                    'Unsupported downward FMA range')
            x=self.value(args[0])
            self.code.append(f'if(!({x}>=0.f && {x}<=1.f))'+'{fail(128u);return;}')
            bits=f'as_type<uint>({x})'
            product=f'(ulong(({bits}&0x7fffffu)|0x800000u)*{int(scale)}ul)'
            return f'float({int(bias)}u+uint({product}>>min(63u,150u-({bits}>>23))))'
        if fn in ('llvm.nvvm.fma.rn.ftz.f','llvm.nvvm.fma.rn.f','llvm.nvvm.ex2.approx.ftz.f32','llvm.nvvm.ex2.approx.ftz.f'):
            fused='.fma.' in fn
            require(len(args)==(3 if fused else 1) and _type(i)=='float' and all(_type(t)=='float' for t in args))
            def flush(x):
                return f'mp_flush({x})' if '.ftz.' in fn else x
            op='fma' if fused else 'precise::exp2'
            return flush(op+'('+','.join(flush(self.value(t)) for t in args)+')')
        if fn=='llvm.nvvm.ex2.approx.f32':
            require(len(args)==1 and _type(i)==_type(args[0])=='float')
            return f'precise::exp2({self.value(args[0])})'
        if fn=='llvm.nvvm.div.full':
            require(len(args)==2 and all(_type(t)=='float' for t in args))
            return f'({self.value(args[0])}/{self.value(args[1])})'
        if fn=='__nvvm_reflect' and len(args)==1 and args[0].value_kind.name=='global_variable':
            if r'constant [17 x i8] c"__CUDA_PREC_SQRT\00"' in str(args[0]):
                return '1u'
        if fn=='llvm.fabs.f16':
            require(len(args)==1 and _type(args[0])==_type(i)=='half')
            return f'abs({self.value(args[0])})'
        if fn in ('llvm.nvvm.fabs.ftz.f32','llvm.nvvm.fabs.f32'):
            require(len(args)==1 and _type(args[0])==_type(i)=='float')
            x=f'abs({self.value(args[0])})'
            return f'({x}<0x1p-126f ? 0.f : {x})' if '.ftz.' in fn else x
        if fn in ('llvm.nvvm.sqrt.rn.f','llvm.nvvm.sqrt.rn.ftz.f',
                  'llvm.nvvm.sqrt.approx.f','llvm.nvvm.sqrt.approx.ftz.f'):
            require(len(args)==1 and _type(args[0])==_type(i)=='float')
            x=self.value(args[0])
            if '.ftz.' in fn:
                x=f'(abs({x})<0x1p-126f ? copysign(0.f,{x}) : {x})'
            return f'precise::sqrt({x})'
        if fn=='__nvvm_reflect':
            require(len(args)==1 and args[0].value_kind.name=='global_variable' and
                    r'constant [11 x i8] c"__CUDA_FTZ\00"' in str(args[0]),'Unknown reflection key')
            return '0u'
        if fn in ('llvm.nvvm.rsqrt.approx.ftz.f','llvm.nvvm.rsqrt.approx.f'):
            x=self.value(args[0])
            if '.ftz.' in fn:
                x=f'(abs({x})<0x1p-126f ? copysign(0.f,{x}) : {x})'
            return f'precise::rsqrt({x})'
        if fn in ('llvm.ctpop.i64','llvm.cttz.i64','llvm.ctlz.i64','llvm.bitreverse.i64'):
            require(_type(i)==_type(args[0])=='i64')
            x=self.value(args[0])
            lo,hi=f'uint({x})',f'uint({x}>>32ul)'
            # Split in two to avoid relying on 64-bit SIMD bit intrinsics.
            if fn=='llvm.ctpop.i64':
                return f'ulong(popcount({lo})+popcount({hi}))'
            if fn=='llvm.cttz.i64':
                return f'ulong({lo} ? ctz({lo}) : 32u+ctz({hi}))'
            if fn=='llvm.ctlz.i64':
                return f'ulong({hi} ? clz({hi}) : 32u+clz({lo}))'
            return f'((ulong(reverse_bits({lo}))<<32ul)|ulong(reverse_bits({hi})))'
        if fn in ('llvm.ctpop.i32','llvm.cttz.i32','llvm.ctlz.i32','llvm.bitreverse.i32'):
            op={'ctpop':'popcount','cttz':'ctz','ctlz':'clz','bitreverse':'reverse_bits'}[fn.split('.')[1]]
            return f'{op}({self.value(args[0])})'
        if fn in ('__activemask','__ballot_sync','__any_sync','__all_sync'):
            require(_type(i)=='i32' and len(args)==(0 if fn=='__activemask' else 2)
                    and all(_type(a)=='i32' for a in args),'Invalid vote')
            self.code.extend(['{','uint bit=1u<<((lane.x+size.x*(lane.y+size.y*lane.z))%32u);',
                              'uint active_bits=simd_sum(bit);'])
            expr='active_bits'
            if args:
                mask,pred=map(self.value,args)
                self.code.append(f'if({mask}!=active_bits){{fail(64u);return;}}')
                expr={'__ballot_sync':f'simd_sum({pred}!=0u ? bit:0u)',
                      '__any_sync':f'uint(simd_any({pred}!=0u))',
                      '__all_sync':f'uint(simd_all({pred}!=0u))'}[fn]
            self.code.append(f'{self.env[i]}={expr};'+'}')
            return
        shuffle=re.fullmatch(r'mp_shuffle_(down|up|idx|xor)_([fi])',fn)
        if shuffle:
            require(len(args)==4 and _type(args[0])=='i32'
                    and (not args[0].is_constant or args[0].get_constant_value()!=0)
                    and args[3].is_constant and args[3].get_constant_value() in (2,4,8,16,32)
                    and _type(i)==('float' if shuffle[2]=='f' else 'i32')
                    and _type(args[1])==_type(i) and _type(args[2])=='i32','Invalid warp shuffle')
            v,d=self.value(args[1]),self.value(args[2])
            width=args[3].get_constant_value()
            self.code.extend(['{','uint warp_lane=(lane.x+size.x*(lane.y+size.y*lane.z))%32u;',
                              'uint active_bits=simd_sum(1u<<warp_lane);',
                              f'if(active_bits!={self.value(args[0])}){{fail(64u);return;}}',
                              f'uint sub=warp_lane%{width}u,delta=uint({d});'])
            dest={'idx':f'delta%{width}u','up':'sub-delta','down':'sub+delta','xor':'warp_lane^delta'}[shuffle[1]]
            self.code.append(f'uint local_src={dest};')
            self.code.append(f'if(delta>31u){{fail(64u);return;}}' if shuffle[1]!='idx' else '')
            if shuffle[1]=='xor':
                # CUDA 12.6 section 7.22.2 allows reads from earlier width groups.
                self.code.append(f'uint target_lane=local_src<warp_lane-sub+{width}u ? local_src : warp_lane;')
            else:
                self.code.append(f'uint target_lane=local_src<{width}u ? warp_lane-sub+local_src : warp_lane;')
            self.code.append('if(!(active_bits&(1u<<target_lane))){fail(64u);return;}')
            self.code.append(f'{self.env[i]}=simd_shuffle({v},ushort(target_lane));'+'}')
            return
        if fn=='llvm.nvvm.shfl.sync.bfly.i32':
            require(self.warps and len(args)==4
                    and all(args[j].is_constant for j in (0,2,3))
                    and args[0].get_constant_value()==0xffffffff and args[3].get_constant_value()==31
                    and args[2].get_constant_value()<32, 'Only convergent full-warp shuffles')
            if len(self.blocks)>1:
                self.code.append('if(simd_sum(1u)!=32u){fail(64u);return;}')
            return f'simd_shuffle_xor({self.value(args[1])},ushort({self.value(args[2])}))'
        reg=re.fullmatch(r'llvm\.nvvm\.read\.ptx\.sreg\.(tid|ctaid|ntid|nctaid)\.([xyz])',fn)
        if reg:
            return f'{_BUILTIN[reg[1]]}.{reg[2]}'
        math=re.fullmatch(r'llvm\.([a-z0-9]+)\.f32',fn)
        if fn=='llvm.pow.f32' and len(args)==2 and args[1].value_kind.name=='constant_fp':
            # Metal pow has a restricted domain for negative bases.
            power=args[1].get_constant_value()
            if power in (2.,3.,4.):
                return '('+'*'.join([self.value(args[0])]*int(power))+')'
        if math and math[1] in _MATH:
            return f'{_MATH[math[1]]}('+','.join(map(self.value,args))+')'
        if fn in ('llvm.fshl.i32','llvm.fshr.i32'):
            require(len(args)==3 and all(_type(a)=='i32' for a in args) and _type(i)=='i32')
            a,b,c=map(self.value,args)
            # Promote the concatenation first so shift-by-zero is defined.
            shift=f'32u-(({c})&31u)' if fn=='llvm.fshl.i32' else f'({c})&31u'
            return f'uint(((ulong({a})<<32)|ulong({b}))>>({shift}))'
        if fn in ('llvm.smax.i64','llvm.smin.i64','llvm.umax.i64','llvm.umin.i64'):
            op=fn.split('.')[1]
            cast='long' if op[0]=='s' else 'ulong'
            return f'ulong({op[1:]}({cast}({self.value(args[0])}),{cast}({self.value(args[1])})))'
        if fn in ('llvm.smax.i32','llvm.smin.i32','llvm.umax.i32','llvm.umin.i32'):
            op=fn.split('.')[1]
            cast='int' if op[0]=='s' else 'uint'
            return f'uint({op[1:]}({cast}({self.value(args[0])}),{cast}({self.value(args[1])})))'
        raise Unsupported('Unlowered function '+fn[:100])

    def emit(self,i,b):
        op=i.opcode
        args=list(i.operands)
        text=str(i)
        out=self.code.append
        if op in ('phi','alloca'):
            return
        if op=='unreachable':
            out('fail(1u);return;')
            return
        for arg in args:
            if arg in self.unknown:
                out(f'if(!valid_{self.env[arg]})'+'{fail(1u);return;}')
        if op=='call' and args[-1].name in ('llvm.memcpy.p0.p0.i64','llvm.memset.p0.i64'):
            dst,src,length,volatile,_=args
            require(dst in self.allocas and length.is_constant and volatile.is_constant
                    and volatile.get_constant_value()==0,'Expected private array initialization')
            slot=self.ptr[dst]
            n,kind=self.private[slot]
            width={'i8':1,'i64':8}.get(kind,4)
            require(length.get_constant_value()==n*width,'Partial private initializer')
            if args[-1].name.startswith('llvm.memset'):
                require(src.is_constant and src.get_constant_value()==0,'Expected zero initializer')
                value='0'
            else:
                origin=self.ptr.get(src)
                require(origin in self.constants and src.value_kind.name=='global_variable'
                        and self.private[origin]==(n,kind),'Expected matching literal table')
                value=f'local{origin}[u]'
            out(f'for(uint u=0;u<{n}u;u++)'+'{'+f'local{slot}[u]={value};known{slot}[u]=true;'+'}')
            return
        if op=='call' and args[-1].name=='llvm.experimental.noalias.scope.decl':
            # Metadata only. Storage overlap checks remain mandatory at launch.
            require(len(args)==2 and _type(args[0])=='metadata' and _type(i)=='void')
            return
        if op=='call' and re.fullmatch(r'llvm\.lifetime\.(?:start|end)\.p0',args[-1].name):
            require(self.ptr.get(args[-2]) in self.private and args[-2] in self.allocas)
            slot=self.ptr[args[-2]]
            out(f'for(uint u=0;u<{self.private[slot][0]}u;u++) known{slot}[u]=false;')
            return
        if self.guard_exit and op in ('load','store','cmpxchg','atomicrmw'):
            out('touched=true;')
        if op=='ret':
            require(not args)
            if self.guard_exit:
                out('if(phase==1u && !touched) idle=true;')
            out('return;')
            return
        if op=='br':
            if len(args)==3:
                out('if('+self.value(args[0])+')')
                self.edge(b,args[2])
            self.edge(b,args[-1] if len(args)==1 else args[1])
            return
        if op=='switch':
            # LLVM 22 exposes switch destinations as operands and stores
            # the case keys separately. Preserve the unsigned bit pattern.
            kind=_type(args[0])
            require(kind in ('i8','i16','i32'))
            bits=int(kind[1:])
            keys=re.findall(r'^\s*'+kind+r' (-?\d+), label ',text,re.M)
            require(len(keys)==len(args)-2)
            for key,dst in zip(keys,args[2:]):
                out(f'if({self.value(args[0])}=={int(key)&((1<<bits)-1)}u)')
                self.edge(b,dst)
            self.edge(b,args[1])
            return
        if op=='cmpxchg':
            self.atomic(i,args[0],args[2],self.value(args[1]))
            return
        if op=='extractvalue' and _type(args[0])=='{ i32, i1 }':
            index=0 if _type(i)=='i32' else 1
            out(f'{self.env[i]}={self.value(args[0])}[{index}];')
            return
        if op=='atomicrmw':
            self.atomic(i,*args)
            return
        if op in ('load','store'):
            require(not re.search(r'\b(atomic|volatile)\b',text))
            # Clang coalesces four adjacent byte clears into an
            # unaligned word store. Keep per-byte bounds and ownership.
            if (op=='store' and re.search(r'store i32 0, ptr %\d+, align 1\b',text)
                    and self.ptr.get(args[1]) in self.byte_outputs
                    and 0<=self.ptr[args[1]]<len(self.args)):
                for j in range(4):
                    self.memory(i,args[1],args[0],zero_byte=j)
                return
            self.memory(i,args[-1],args[0] if op=='store' else None)
            return
        if op=='call':
            expr=self.call(i,args)
            if expr is not None:
                out(f'{self.env[i]}={expr};')
            return
        if self.warps:
            from . import vectors
            if _type(i) in vectors.TYPES or op=='extractelement' and _type(args[0]) in vectors.TYPES:
                return vectors.emit(self,i,args)
        if self.warps and op in ('ptrtoint','insertelement','extractelement','extractvalue'):
            from . import tile
            return tile.vector(self,i,args)
        if self.warps and _type(i) in ('<2 x float>','<2 x i32>') and op in ('shufflevector','shl','sdiv','srem','udiv','urem'):
            from .tile import pair
            out(f'{self.env[i]}={pair(self,i,args)};')
            return
        dst=self.types[_type(i)]
        # A directly bound pointer is non-null. Generate() requires a
        # typed access for this slot and launch() validates the tensor.
        # CuPy optional arguments are specialized before reaching here.
        if (op=='icmp' and args[0] in self.args and _type(args[0])=='ptr'
                and args[1].value_kind.name=='constant_pointer_null'):
            require('icmp eq ptr ' in text or 'icmp ne ptr ' in text)
            out(f'{self.env[i]}='+('true;' if 'icmp ne ptr ' in text else 'false;'))
            return
        if self.wide and i in self.direct:
            from .wide import constant
            xs=[constant(a.get_constant_value(),True) if a.value_kind.name=='constant_fp'
                else self.value(a) for a in args]
            if not any(a.is_constant for a in args):
                # Bound residual roundoff of the two-word sum well
                # above its error for an i32 plus a bounded literal.
                a,b=xs
                out(f'if(abs((({a}).x-({b}).x)+(({a}).y-({b}).y))<=0x1p-40f*(32.f+abs(({a}).x)+abs(({b}).x)))'+'{fail(128u);return;}')
        else:
            xs=list(map(self.value,args))
        x=xs[0]
        t=_type(args[0])
        if op=='getelementptr':
            if self.ptr[i] in self.shared and '%struct.float2' in text and len(args) in (3,4):
                pair=re.search(r'\[(\d+) x (?:\[(\d+) x )?%struct\.float2\]\]?,',text)
                if pair:
                    n,elem=self.shared[self.ptr[i]]
                    width=int(pair[2] or 1)
                    require(elem=='float' and n and n%(2*int(pair[1])*width)==0
                            and self.layouts.get('struct.float2')==('float','float')
                            and args[1].is_constant and args[1].get_constant_value()==0
                            and (pair[2] or len(args)==3),'Invalid shared float pair stride')
                    row=f'ulong({_SIGN[_type(args[2])]}({xs[2]}))'
                    col=f'ulong({_SIGN[_type(args[3])]}({xs[3]}))' if len(args)==4 else '0ul'
                    out(f'{self.env[i]}=long(ulong({x})+2ul*({row}*{width}ul+{col}));')
                    return
            if self.ptr[i] in self.constants and len(args) in (3,4):
                matrix=re.search(r'\[(\d+) x \[(\d+) x (i32|i64)\]\],',text)
                if matrix:
                    n,elem=self.private[self.ptr[i]]
                    require(matrix[3]==elem and int(matrix[1])*int(matrix[2])==n
                            and args[1].is_constant and args[1].get_constant_value()==0)
                    row=f'ulong({_SIGN[_type(args[2])]}({xs[2]}))'
                    col=f'ulong({_SIGN[_type(args[3])]}({xs[3]}))' if len(args)==4 else '0ul'
                    out(f'{self.env[i]}=long(ulong({x})+{row}*{matrix[2]}ul+{col});')
                    return
            if len(args)==3 and self.ptr[i] in self.shared:
                matrix=re.search(r'\[(\d+) x \[(\d+) x (float|i32)\]\],',text)
                if matrix:
                    n,elem=self.shared[self.ptr[i]]
                    require(matrix[3]==elem and int(matrix[1])*int(matrix[2])==n
                            and args[1].is_constant and args[1].get_constant_value()==0)
                    row=f'ulong({_SIGN[_type(args[2])]}({xs[2]}))'
                    out(f'{self.env[i]}=long(ulong({x})+{row}*{matrix[2]}ul);')
                    return
            if len(args)==4 and self.ptr[i] in self.shared:
                n,elem=self.shared[self.ptr[i]]
                matrix=re.search(r'\[(\d+) x \[(\d+) x (float|i32)\]\],',text)
                require(matrix and matrix[3]==elem and int(matrix[1])*int(matrix[2])==n
                        and args[1].is_constant and args[1].get_constant_value()==0,'Invalid matrix stride')
                row,col=[f'ulong({_SIGN[_type(a)]}({self.value(a)}))' for a in args[2:]]
                out(f'{self.env[i]}=long(ulong({x})+{row}*{matrix[2]}ul+{col});')
                return
            if len(args)==3 and (self.ptr[i] in self.shared or self.ptr[i] in self.private):
                n,elem=(self.shared if self.ptr[i] in self.shared else self.private)[self.ptr[i]]
                # Clang can fold a constant matrix row into the pointer.
                # The GEP then describes one row of the original allocation.
                row=re.search(r'getelementptr (?:(?:inbounds|nuw|nusw) )*\[(\d+) x (float|i32|i8|i64|half)\],',text)
                require(args[1].is_constant and args[1].get_constant_value()==0 and row and
                        row[2]==elem and (int(row[1])==n or 0<int(row[1])<n and n%int(row[1])==0),
                        'Invalid shared offset')
                out(f'{self.env[i]}=long(ulong({x})+ulong({_SIGN[_type(args[2])]}({xs[2]})));')
                return
            vector=re.search(r'getelementptr (?:(?:inbounds|nuw|nusw) )*%struct\.(float|uint|int|uchar)([234]),',text)
            pair=re.search(r'getelementptr (?:(?:inbounds|nuw|nusw) )*%struct\.complex,',text)
            if vector and vector[1]=='float' and vector[2]=='2' and self.ptr[i] in self.shared:
                pair=vector
            if pair and (0<=self.ptr[i]<len(self.args) or self.ptr[i] in self.shared):
                require(self.layouts.get('struct.float2' if vector else 'struct.complex')==('float','float') and len(args) in (2,3)
                        and _type(args[1]) in _SIGN,'Invalid complex layout')
                require(len(args)==2 or (args[2].is_constant and _type(args[2])=='i32'
                        and args[2].get_constant_value() in (0,1)))
                field=0 if len(args)==2 else args[2].get_constant_value()
                idx=f'ulong({_SIGN[_type(args[1])]}({xs[1]}))'
                unit=1 if self.ptr[i] in self.shared else 4
                if unit==4:
                    self.float_pairs.add(self.ptr[i])
                if unit==1:
                    require(self.shared[self.ptr[i]][1]=='float')
                out(f'{self.env[i]}=long(ulong({x})+{idx}*{2*unit}ul+{field*unit}ul);')
                return
            if vector and 0<=self.ptr[i]<len(self.args):
                width=int(vector[2])
                elem={'float':'float','uchar':'i8'}.get(vector[1],'i32')
                require(self.layouts.get('struct.'+vector[1]+vector[2])==(elem,)*width,
                        'Invalid vector layout')
                unit=1 if vector[1]=='uchar' else 4
                require(len(args) in (2,3) and _type(args[1]) in _SIGN)
                field=0
                if len(args)==3:
                    require(args[2].is_constant and _type(args[2])=='i32')
                    field=args[2].get_constant_value()
                    require(field<width)
                idx=f'ulong({_SIGN[_type(args[1])]}({xs[1]}))'
                out(f'{self.env[i]}=long(ulong({x})+{idx}*{unit*width}ul+{field*unit}ul);')
                return
            gep=re.search(r'getelementptr (?:(?:inbounds|nuw|nusw) )*(float|i32|i64|i8|i16|half|bfloat),',text)
            require(len(args)==2 and gep,'Expected a scalar pointer stride')
            offset=f'{_SIGN[_type(args[1])]}({xs[1]})'
            size=8 if gep[1]=='i64' else 1 if gep[1]=='i8' else 2 if gep[1] in _SMALL else 4
            if self.ptr[i] in self.shared or self.ptr[i] in self.private:
                elem=(self.private if self.ptr[i] in self.private else self.shared)[self.ptr[i]][1]
                stride={'i8':1,'i64':8,'half':2}.get(elem,4)
                if size==1 and stride!=1 and args[1].is_constant:
                    delta=args[1].get_constant_value()
                    require(delta%stride==0,'Unaligned local pointer')
                    offset=f'{delta//stride}ul'
                    size=stride
                if size==1 and stride!=1:
                    out(f'if(ulong({offset})%{stride}ul)'+'{fail(1u);return;}')
                    offset=f'(long({offset})/{stride}l)'
                    size=stride
                if size==8 and self.ptr[i] in self.shared and elem=='float':
                    offset=f'(ulong({offset})*2ul)'
                    size=4
                require(size==stride,'Shared pointer stride mismatch')
                size=1
            expr=f'long(ulong({x})+ulong({offset})*{size}ul)'
        elif op=='fpext' and _type(i)=='double':
            expr=f'float2(float({x}),0.f)'
        elif op=='fptrunc' and t=='double':
            expr=f'({x}).x'
        elif op in _BINARY and t=='double':
            expr=f'mp_{op}({x},{xs[1]})'
        elif op in _BINARY:
            expr=f'({x} {_BINARY[op]} {xs[1]})'
        elif op=='freeze':
            expr=x
        elif op=='fneg':
            expr=f'-({x})'
        elif op in ('zext','trunc','sext'):
            if op=='sext':
                x=f'(-int({x}))' if t=='i1' else f'{_SIGN[t]}({x})'
            expr=f'{dst}({x})' if dst!='bool' else f'bool(({x}) & 1u)'
        elif op=='bitcast':
            require({t,_type(i)} in ({'float','i32'},{'half','i16'},{'bfloat','i16'},{'float','<1 x i32>'},{'<2 x i32>','<2 x float>'}))
            expr=f'as_type<{dst}>({x})'
        elif op in ('fpext','fptrunc'):
            require({t,_type(i)} in ({'float','half'},{'float','bfloat'}))
            expr=f'{dst}({x})'
        elif op in ('fptosi','fptoui') and t=='double':
            # Keep the checked integer domain symmetric with widening.
            out(f'if(abs(({x}).x)>0x1p32f || abs(({x}).y)>0x1p10f)'+'{fail(4u);return;}')
            val=f'mp_truncate({x})'
            signed=op=='fptosi'
            bits=min(32,int(_type(i)[1:])-int(signed))
            low=-(1<<bits) if signed else 0
            out(f'if({val}<{low}l || {val}>={1<<bits}l)'+'{fail(4u);return;}')
            expr=f'{dst}({val})'
        elif op in ('fptosi','fptoui'):
            target=_type(i)
            require(t=='float' and target in _SIGN)
            signed=op=='fptosi'
            bits=int(target[1:])-int(signed)
            cast=_SIGN[target] if signed else dst
            lo,hi=f'-0x1p{bits}f' if signed else '0.f',f'0x1p{bits}f'
            # LLVM checks representability after truncation toward zero.
            out(f'if(!(trunc({x})>={lo} && trunc({x})<{hi}))'+'{fail(4u);return;}')
            expr=f'{dst}({cast}({x}))'
        elif op in ('sitofp','uitofp') and _type(i)=='double':
            # Integers in this interval split exactly into two FP32 words.
            signed=op=='sitofp'
            value=f'long({_SIGN[t]}({x}))' if signed else f'ulong({x})'
            if t=='i64':
                cond=f'{value} < -4294967296l || {value} > 4294967296l' if signed else f'{value}>4294967296ul'
                out(f'if({cond})'+'{fail(128u);return;}')
            high=f'float({value})'
            expr=f'float2({high},float(long({value})-long({high})))'
        elif op in ('sitofp','uitofp'):
            expr=f'float({_SIGN[t]}({x}))' if op=='sitofp' else f'float({x})'
        elif op in ('icmp','fcmp'):
            cond=re.search(r'\b[if]cmp (?:samesign )?(\w+) ',text)[1]
            y=xs[1]
            if op=='icmp':
                require(t in ('i1','i8','i16','i32','i64'))
                if cond.startswith('s'):
                    x,y=f'{_SIGN[t]}({x})',f'{_SIGN[t]}({y})'
                expr=f'({x} {_TEST[cond[-2:]]} {y})'
            elif t=='<2 x float>':
                require(self.warps and cond in ('ogt','oge','olt','ole','oeq','une'))
                expr=f'({x} {_TEST[cond[1:]]} {y})'
            elif t=='double':
                require(len(cond)==3 and cond[0] in 'ou' and cond[1:] in _TEST)
                sign=_TEST[cond[1:]]
                expr=f'(({x}).x==({y}).x ? ({x}).y {sign} ({y}).y : ({x}).x {sign} ({y}).x)'
                nan=f'(isnan(({x}).x) || isnan(({y}).x))'
                if cond[0]=='u':
                    expr=f'({nan} || {expr})'
                elif cond=='one':
                    expr=f'(!{nan} && {expr})'
            else:
                if cond in ('uno','ord') and t in ('float','half'):
                    neg='!' if cond=='ord' else ''
                    out(f'{self.env[i]}={neg}(isnan({x}) || isnan({y}));')
                    return
                require(cond[0] in 'ou' and len(cond)==3 and cond[1:] in _TEST)
                expr=f'({x} {_TEST[cond[1:]]} {y})'
                if cond[0]=='u':
                    expr=f'(isnan({x}) || isnan({y}) || {expr})'
                elif cond=='one':
                    expr=f'(!isnan({x}) && !isnan({y}) && {expr})'
        elif op=='select':
            if i in self.load_choices:
                out(f'cached_{self.env[i]}=bool({x});')
            if t=='<2 x i1>':
                require(self.warps and _type(i) in ('<2 x float>','<2 x i32>'))
                expr=f'select({xs[2]},{xs[1]},{x})'
            else:
                expr=f'({x} ? {xs[1]} : {xs[2]})'
        elif op in ('shl','lshr','ashr'):
            require(t in _SIGN)
            out(f'if({xs[1]}>={int(t[1:])}u)'+'{fail(4u);return;}')
            if op=='ashr':
                x=f'{_SIGN[t]}({x})'
            symbol='<<' if op=='shl' else '>>'
            expr=f'{dst}({x} {symbol} {xs[1]})'
        elif op in ('udiv','urem','sdiv','srem'):
            require(t in _SIGN)
            y=xs[1]
            out(f'if(!({y}))'+'{fail(4u);return;}')
            if op.startswith('s'):
                bits=int(t[1:])
                out(f'if(({x})=={1<<(bits-1)}ul && ({y})=={(1<<bits)-1}ul)'+'{fail(4u);return;}')
                x,y=f'{_SIGN[t]}({x})',f'{_SIGN[t]}({y})'
            symbol='/' if op.endswith('div') else '%'
            expr=f'{dst}({x} {symbol} {y})'
        else:
            raise Unsupported('No Metal lowering for LLVM '+op)
        out(f'{self.env[i]}={expr};')
        if _type(i)=='double' and self.ordered and op=='fadd':
            # Both terms must fit within the 53 significant bits of the
            # source operation, including the residual kept by TwoSum.
            out(f'if(({x}).x!=0.f && ({xs[1]}).x!=0.f && (abs(({x}).x)>abs(({xs[1]}).x)*0x1p28f || abs(({xs[1]}).x)>abs(({x}).x)*0x1p28f))'+'{fail(128u);return;}')
        if _type(i)=='double' and (not self.ordered or op in ('fmul','fadd')):
            val=self.env[i]
            out(f'if(!all(isfinite({val})) || ({val}.x!=0.f && abs({val}.x)<0x1p-100f) || abs({val}.x)>0x1p100f)'+'{fail(128u);return;}')
            if op in ('fmul','fdiv'):
                out(f'if({val}.x==0.f && ({x}).x!=0.f && ({xs[1]}).x!=0.f)'+'{fail(128u);return;}')

    def barrier(self):
        self.code.append(f'next={self.continuation}u; break; }} case {self.continuation}: '+'{')
        self.continuation+=1

    def generate(self):
        from .shared import synchronized_loops
        latches,joins=synchronized_loops(self.blocks,self.ptr,self.shared) if self.shared and not self.warps else (set(),set())
        for b in self.blocks:
            self.code.append(f'case {self.labels[b]}: '+'{')
            # Reconverge at the entry to a full-warp shuffle block.
            # Wait before any side effects. A missing participant still
            # fails at the bounded interpreter budget or the mask check.
            for inst in b.instructions:
                if inst.opcode=='call':
                    operands=list(inst.operands)
                    if operands[-1].name.startswith('llvm.nvvm.barrier'):
                        break
                    if (operands[-1].name.startswith('mp_shuffle_') and
                            operands[0].is_constant and operands[0].get_constant_value()==0xffffffff):
                        self.code.append('if(simd_sum(1u)!=32u)continue;')
                        break
            if b in joins:
                self.barrier()
            after_barrier=False
            for i in b.instructions:
                if b in latches and i.opcode=='br' and not after_barrier:
                    self.barrier()
                before=self.continuation
                self.emit(i,b)
                # A uniform broadcast immediately following a block barrier
                # must finish before any lane reuses its shared reduction slot.
                # Yield outside divergent control flow and keep hazard checks.
                if after_barrier and i.opcode=='load':
                    ptr,=i.operands
                    if ptr.is_constant and self.ptr.get(ptr) in self.shared:
                        self.barrier()
                after_barrier=i.opcode=='call' and self.continuation!=before
            self.code.append('}')
        # Count actual Metal bindings, including each writable buffer's
        # coverage marks. Pack lengths only when the plain ABI cannot fit.
        scalar_count=sum(not a.type.is_pointer for a in self.args)
        bindings=sum(2+int(role in ('write','inout')) for role,_ in self.access.values())
        bindings+=1 if len(self.args)>16 else scalar_count
        bindings+=bool(self.dimensions)+int(sum(self.storage)>3583)
        self.packed_sizes=bindings>30
        pack=self.packed_sizes or len(self.args)>16
        abi=[]
        for j,a in enumerate(self.args):
            if a.type.is_pointer:
                if j not in self.access and not any(a==v for i in self.ops for v in i.operands):
                    abi.append(('unused',None))
                    continue
                require(j in self.access,'Unused or untyped pointer parameter')
                spec=self.access[j]
                abi.append(spec)
                const='const ' if spec[0]=='read' else ''
                word='uchar' if spec[1]=='i8' else 'ulong' if spec[1]=='i64' else 'ushort' if spec[1] in _SMALL else 'uint'
                if spec[0]=='atomic':
                    word={'float':'atomic_float','i32':'atomic_int','half':'atomic_uint','i64':'atomic_uint'}[spec[1]]
                self.signature.append(f'device {const}{word} *b{j}')
                if self.packed_sizes:
                    self.declarations.append(f'int n{j}=int(mp_params[{j}]);')
                else:
                    self.signature.append(f'constant int &n{j}')
                if spec[0] in ('write','inout'):
                    self.signature.append(f'device atomic_uint *seen{j}')
            else:
                abi.append(('scalar',_type(a)))
                if pack:
                    # Pack scalar metadata in 8-byte slots, preserving its bit pattern.
                    word={'i1':'int','i8':'int','i16':'int','i32':'int','float':'float','i64':'long'}[_type(a)]
                    raw=f'mp_params[{j}]'
                    if word!='long':
                        raw=f'uint({raw})'
                    self.declarations.append(f'{word} a{j}=as_type<{word}>({raw});')
                else:
                    self.signature.append(('constant '+{'i1':'int','i8':'int','i16':'int','i32':'int','float':'float','i64':'long'}[_type(a)]+' &')+f'a{j}')
        if pack:
            self.signature.append('constant ulong *mp_params')
        if self.dimensions:
            self.signature.append("constant int *mp_layout")
        shared_words=sum(self.storage)
        self.scratch_words=shared_words*2 if shared_words>3583 else 0
        if self.scratch_words:
            self.signature.append('device atomic_uint *scratch')
        require(any(t in ('write','atomic','inout') for t,_ in abi) and len(self.signature)<=30,'Unsupported launch ABI')
        self.signature+=['device atomic_uint *errors','uint3 lane [[thread_position_in_threadgroup]]',
                         'uint3 group_id [[threadgroup_position_in_grid]]',
                         'uint3 size [[threads_per_threadgroup]]','uint3 groups [[threadgroups_per_grid]]']
        if self.shared or self.continuation!=len(self.blocks):
            self.signature+=['uint simd_id [[simdgroup_index_in_threadgroup]]',
                             'uint simd_lane [[thread_index_in_simdgroup]]',
                             'uint simd_count [[simdgroups_per_threadgroup]]']
            from .shared import execution
            body=execution(self.code,self.shared)
            if (self.mixed or self.atomic_reads) and not self.scratch_words:
                body=[s.replace('mem_flags::mem_threadgroup','mem_flags::mem_threadgroup | mem_flags::mem_device') for s in body]
        else:
            limit=65536 if self.private else 16384
            body=['const uint phase=1u; uint pc=0; for(uint step=0;step<'+str(limit)+';step++){switch(pc){',*self.code,
                  'default: fail(8u);return;}}fail(8u); }']
        from .tile import matrix_source
        from . import wide
        return tuple(abi),'\n'.join(['#include <metal_stdlib>','using namespace metal;',
           '#pragma METAL fp math_mode(safe)','#pragma METAL fp contract(off)',
           '#define fail(e) atomic_fetch_or_explicit(errors,e,memory_order_relaxed)',
           'inline float mp_flush(float x){return abs(x)<0x1p-126f ? copysign(0.f,x) : x;}',
           wide.SOURCE if self.wide else '',
           matrix_source(self.matrix_kind) if hasattr(self,'matrix_kind') else '',
           'kernel void mp_run('+', '.join(self.signature)+'){',*self.declarations,
           *body])


def lower(fn,warps,capacity=0):
    require('ptx_kernel void ' in str(fn).split('{',1)[0] and not fn.is_declaration,
            'Expected a CUDA kernel definition')
    gen=_Emitter(fn,warps,capacity)
    abi,msl=gen.generate()
    sizes=gen.storage
    limit=(3583-sum(sizes))*4 if 0 in sizes else None
    max_threads=1024
    if not warps:
        for attr in fn.attributes:
            match=re.search(rb'"nvvm\.maxntid"="([^"]+)"',attr)
            if match:
                require(match[1].isdigit() and 0<int(match[1])<=1024,'Invalid launch bound')
                max_threads=int(match[1])
    return Kernel(fn.name,abi,msl,len(gen.blocks),len(gen.ops),warps,limit,gen.scratch_words,max_threads,tuple(sorted(gen.dimensions.items())),gen.packed_sizes,
                  packed_float_inputs=tuple(sorted(j for j in gen.float_pairs if abi[j]==('read','i64'))))
