"""Lower verified LLVM SSA and control flow to checked Metal.

No original identifiers or user expression strings are copied into MSL.
Each global pointer carries a known allocation identity and a dynamic
element offset. PHIs are parallel copies on predecessor edges.
"""
from dataclasses import dataclass, field
from functools import lru_cache
import re
import struct

from ..runtime import Unsupported
from . import atomic as atomic_ops

# Ordered kernels have a single physical writer. Reserve one status bit
# for its final acknowledgement, separate from every fault bit.
ORDERED_COMPLETE = 1 << 10


def require(ok, message='Unsupported LLVM operation'):
    if not ok:
        raise Unsupported(message)


def _switch_cases(kind, text, operands):
    """Normalize LLVM 20's interleaved keys and LLVM 22's label-only operands."""
    require(kind in ('i8', 'i16', 'i32', 'i64'), 'Unsupported switch width')
    mask = (1 << int(kind[1:])) - 1
    keys = [int(n) & mask for n in re.findall(r'^\s*'+kind+r' (-?\d+), label ', text, re.M)]
    if operands and operands[0].value_kind.name == 'constant_int':
        require(len(operands) == 2 * len(keys), 'Invalid LLVM switch operand count')
        for expected, key in zip(keys, operands[::2], strict=True):
            require(key.value_kind.name == 'constant_int' and _type(key) == kind
                    and key.get_constant_value() == expected, 'Inconsistent LLVM switch key')
        operands = operands[1::2]
    require(len(operands) == len(keys) and len(set(keys)) == len(keys)
            and all(x.value_kind.name == 'basic_block' for x in operands),
            'Invalid LLVM switch destinations')
    return zip(keys, operands, strict=True)


# Larger extern arrays share the existing checked per-block device arena.
# Rebuild the full ABI, including the extra scratch argument and barriers.
MAX_DYNAMIC_BYTES = 32768


@lru_cache(maxsize=16)
def _spill(text, name, words):
    from .frontend import from_llvm
    return from_llvm(text, name, _dynamic_words=words)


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
    textures: tuple = ()
    ordered_grid: bool = False
    narrow_cas: tuple = ()
    tables: tuple = ()
    segments: tuple = ()
    grouped_inputs: bool = False
    shared_unit: int = 4
    pointer_outputs: tuple = ()
    byte_packets: tuple = ()
    snapshot_slots: tuple = ()
    scalar_bounds: tuple = ()
    nullable_ir: str | None = field(default=None, repr=False)

    dynamic_ir: str | None = field(default=None, repr=False)
    required_block: tuple = ()

    def storage_plan(self, size):
        if (self.dynamic_ir is not None and type(size) is int
                and self.dynamic_limit < size <= MAX_DYNAMIC_BYTES and size % 4 == 0):
            plan = _spill(self.dynamic_ir, self.name, size // 4)
            require(plan.parameters == self.parameters and plan.scratch_words > 0,
                    'Incompatible shared specialization')
            return plan, 0
        return self, size

    def for_arguments(self,args):
        """Resolve nullable buffers before binding the final element types."""
        if self.nullable_ir is None:
            return self
        require(type(args) in (list,tuple) and len(args)==len(self.parameters),
                'Invalid optional launch arguments')
        if any(v is None and role!='unused' for v,(role,_) in zip(args,self.parameters)):
            from .specialize import specialize
            return specialize(self.nullable_ir,self.name,tuple(args))
        return self

    def launch(self, grid, block, args, *, full=False, shared_mem=0):
        from .launch import run
        if self.nullable_ir is not None:
            require(type(args) in (list,tuple),'Invalid optional launch arguments')
            args=tuple(args)
        return run(self.for_arguments(args),grid,block,args,full=full,shared_mem=shared_mem)

    def specialized(self,shared_mem):
        require(type(shared_mem) is int,'Expected an integer shared memory size')
        if self.dynamic_limit is None:
            require(shared_mem==0,'Kernel has no dynamic storage')
            return self.source
        require(0<shared_mem<=self.dynamic_limit and shared_mem%self.shared_unit==0,
                'Invalid dynamic shared memory size')
        return f'#define MP_SHARED_SIZE {shared_mem//self.shared_unit}u\n'+self.source

    def compile(self, *, shared_mem=0):
        from .launch import pipeline
        plan, size = self.storage_plan(shared_mem)
        pipeline(plan, plan.specialized(size))


_TYPES={'i33':'ulong','double':'float2','i8':'uchar','{ i32, i1 }':'uint2','{ i64, i1 }':'ulong2','half':'half','bfloat':'bfloat','i16':'ushort','i1':'bool','i32':'uint','i64':'ulong','float':'float','ptr':'long','ptr addrspace(1)':'long'}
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

_HINT_OTHER=r'ptr asm sideeffect "mov.u32 $0, $1;\0A\09@$4 ld.global.L1::evict_last.L2::cache_hint.b32 { $0 }, [ $2 + 0 ], $3;", "=r,r,l,l,b"'
_HINT_ALL=r'ptr asm sideeffect "mov.u32 $0, 0x0;\0A\09ld.global.L1::evict_last.L2::cache_hint.b32 { $0 }, [ $1 + 0 ], $2;", "=r,l,l"'


def _memory_forms(template):
    return {template.replace('32',str(width)).replace('r,',reg+','):f'i{width}'
            for width,reg in ((16,'c'),(32,'r'),(64,'l'))}


# Both policies affect cache residency only. Canonicalize exactly the
# known scalar forms, keeping the policy token opaque to arithmetic.
_CACHE_ASM={s.replace('evict_last','evict_first'):s for s in (_POLICY,_HINT_LD,_HINT_OTHER,_HINT_ALL)}


def cache_asm(callee):
    asm=str(callee)
    return _CACHE_ASM.get(asm,asm)


_ZERO_LOADS=_memory_forms(_ZERO_LD)
_LOADS=_memory_forms(_LD)
_STORES=_memory_forms(_ST)
_SMALL=('half','bfloat','i16')


def _type(v):
    return str(v.type)


class _Emitter:
    def __init__(self,fn,warps,capacity,lifted=False,dynamic_words=0):
        self.layouts={s.name:tuple(map(str,s.elements)) for s in fn.module.struct_types
                      if not s.is_opaque_struct}
        self.record_sizes={}
        if not warps and str(fn.module.triple).startswith('nvptx64-'):
            from llvmlite import binding as llvm
            # Use LLVM's verified module layout, including tail padding.
            with llvm.create_target_data(fn.module.data_layout) as layout:
                for st in fn.module.struct_types:
                    if (not st.is_opaque_struct and not st.is_packed_struct and
                        all(str(t) in ('float','i32','i64') or t.is_array for t in st.elements)):
                        self.record_sizes[st.name]=layout.get_abi_size(st)
        self.warps=warps
        self.args=list(fn.arguments)
        if warps:
            require(len(self.args)>2 and all(str(a.type)=='ptr addrspace(1)' and not any(
                a==v for b in fn.blocks for i in b.instructions for v in i.operands)
                for a in self.args[-2:]),'Triton scratch arguments must be unused')
            self.args=self.args[:-2]
        self.blocks=list(fn.blocks)
        self.ops=[i for b in self.blocks for i in b.instructions]
        # Extra space for cloned SM89 callees. The execution and memory
        # limits remain independent of this compile-time budget.
        # Triton unrolls regular dot products into long runs of scalar
        # FMAs. Charge those against a separate, bounded linear allowance.
        instruction_limit=16384 if lifted else 4096
        if warps and len(self.blocks)<=8 and 4096<len(self.ops)<=8192:
            products=sum(op.opcode=='call' and list(op.operands)[-1].name in
                         ('llvm.fmuladd.f32','llvm.fma.f32') for op in self.ops)
            instruction_limit+=min(products,4096)
        require(0<len(self.blocks)<=(1280 if lifted else 224) and len(self.ops)<=instruction_limit and 1<=len(self.args)<=64,
                'Kernel exceeds compiler resource bounds')
        # Contract only two explicitly eligible FP32 operations. Requiring
        # one local use avoids changing a rounded product shared by a second
        # consumer, or reading an operand from a previous loop iteration.
        self.contractions = {}
        products = {i: i for i in self.ops if i.opcode == "fmul" and "fmul contract float " in str(i)}
        if products:
            from collections import Counter
            uses = Counter(v for inst in self.ops for v in inst.operands if v in products)
            for inst in self.ops:
                if inst.opcode not in ("fadd","fsub") or " contract float " not in str(inst):
                    continue
                for side, operand in enumerate(inst.operands):
                    product = products.get(operand)
                    if product is not None and uses[operand] == 1 and product.block == inst.block:
                        self.contractions[inst] = (side, tuple(product.operands))
                        break
        self.byte_packets=set()
        self.elementary=False
        self.directed=False
        self.ex2_ftz=False
        self.wide=any(_type(i)=='double' or any(_type(a)=='double' for a in i.operands) for i in self.ops)
        self.binary=self.wide and any(op.opcode in ('load','atomicrmw') and _type(op)=='double'
            or op.opcode=='store' and _type(next(iter(op.operands)))=='double' for op in self.ops)
        if self.wide and not self.binary:
            from .binary64 import needs_integer_rounding, ELEMENTARY
            self.binary=needs_integer_rounding(self.ops) or any(
                op.opcode=='bitcast' and {_type(op),_type(next(iter(op.operands)))}=={'double','i64'}
                for op in self.ops) or any(
                op.opcode=='call' and list(op.operands)[-1].name in (*ELEMENTARY,'mp_sqrt_double','mp_mul_up_double','llvm.fma.f64')
                for op in self.ops)
        if self.wide and any(op.opcode=='phi' and _type(op)=='double' for op in self.ops) and any(op.opcode=='fdiv' and _type(op)=='double' for op in self.ops) and any(
                op.opcode=='fcmp' and _type(next(iter(op.operands)))=='double' for op in self.ops):
            self.binary=True
        if self.binary:
            from .binary64 import validate
            if warps:
                # Libdevice argument reduction can scale an i64 polynomial
                # through binary64. Only allow local, narrowed temporaries.
                require(needs_integer_rounding(self.ops) and not any(
                    _type(i)=='double' and i.opcode not in ('sitofp','fmul','fadd','fsub','fneg')
                    for i in self.ops), 'Unsupported Triton double arithmetic')
            validate(self.ops)
            self.wide=False
            self.ordered=False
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
        self.textures={}
        from .shared import regions, words
        self.shared={}
        for j,(spec,aliases) in enumerate(regions(fn,self.ops),len(self.args)):
            self.shared[j]=spec
            for ptr,offset in aliases.items():
                self.ptr[ptr]=j
                self.env[ptr]=f'{offset}L'
        self.dynamic_slot = None
        if dynamic_words:
            require(not warps and not capacity and len(self.shared) == 1
                    and 3583 < dynamic_words <= MAX_DYNAMIC_BYTES // 4)
            slot, = self.shared
            n, kind = self.shared[slot]
            require(n == 0 and kind in ('float', 'i32'))
            self.shared[slot] = (dynamic_words, kind)
            self.dynamic_slot = slot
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
        if self.binary:
            self.types=dict(self.types,double='ulong')
        for j,a in enumerate(self.args):
            t=_type(a)
            if a.type.is_pointer:
                require(t in ('ptr','ptr addrspace(1)'))
                self.ptr[a]=j
                self.env[a]='0L'
            else:
                require(t in ('float','i1','i8','i16','i32','i64') or self.binary and t=='double',
                        'Unsupported scalar parameter')
                self.env[a]=f'a{j}' if t=='float' else f'{self.types[t]}(a{j})'
        check_i33=any(_type(i)=='i33' for i in self.ops)
        for j,i in enumerate(self.ops):
            t=_type(i)
            # Loop strength reduction can introduce a 33-bit triangular
            # product. Limit this width to internal unsigned arithmetic.
            if check_i33 and (t=='i33' or any(_type(a)=='i33' for a in i.operands)):
                require(i.opcode in ('phi','add','sub','mul','lshr','and','or','xor')
                        or i.opcode=='zext' and t=='i33' and _type(next(i.operands))=='i32'
                        or i.opcode=='trunc' and t=='i32' and _type(next(i.operands))=='i33',
                        'Unsupported i33 operation')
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
                require(not warps and (_type(op) in ('float','i1','i32','i64') or self.binary and _type(op)=='double'))
                self.declarations.append(f'bool valid_{self.env[op]}=false;')
        # A direct load from a phi may select cached shared data or a
        # global tail. Keep the predecessor's allocation ID alongside
        # the offset. Never merge address spaces or permit a mixed store.
        self.pixel_choices={}
        self.pixel_offsets={}
        self.store_choices={}
        self.updates=set()
        self.store_paths={}
        self.load_choices={}
        self.offset_choices={}
        # Solve pointer provenance to a fixed point, including backedges.
        self.private={}
        self.allocas=set()
        self.constants=set()
        self.table_source=[]
        # A standalone RawKernel cannot rebind device globals. Import
        # initialized integer tables only through checked, read-only
        # addresses. Any store (including via an alias) must fail.
        aliases={}
        for op in self.ops:
            for a in op.operands:
                if a.value_kind.name!='constant_expr':
                    continue
                match=re.fullmatch(r'ptr addrspacecast \(ptr addrspace\(([14])\) @([\w.$]+) to ptr\)',str(a))
                if match:
                    aliases[match[2]]=a
        total=0
        for v in fn.module.global_variables:
            if v.name not in aliases:
                continue
            spec=re.fullmatch(r'\[(\d+) x (i16|i32|i64)\]',str(v.global_value_type))
            if not spec or not re.search(r'addrspace\([14]\) (?:externally_initialized )?(?:constant|global) \[',str(v)):
                continue
            n,kind=int(spec[1]),spec[2]
            bits=int(kind[1:])
            values=re.findall(r'\b'+kind+r' (-?\d+)(?=,|\])',str(v))
            total+=n*bits//8
            require(n>0 and n==len(values) and total<=32768,'Invalid device table')
            slot=len(self.args)+len(self.shared)+len(self.private)
            ptr=aliases[v.name]
            self.ptr[ptr]=slot
            self.env[ptr]='0L'
            for op in self.ops:
                for arg in op.operands:
                    if arg.value_kind.name!='constant_expr':continue
                    gep=re.fullmatch(r'ptr getelementptr (?:inbounds )?(?:nuw )?\(i8, '+re.escape(str(ptr))+r', i64 (\d+)\)',str(arg))
                    if gep:
                        offset=int(gep[1])
                        require(offset*8%bits==0 and offset*8<n*bits)
                        self.ptr[arg]=slot
                        self.env[arg]=str(offset*8//bits)+'L'
            self.private[slot]=(n,kind)
            self.constants.add(slot)
            data=','.join(str(int(x)&((1<<bits)-1))+('ul' if bits==64 else 'u') for x in values)
            self.table_source.append(f'constant {_TYPES[kind]} local{slot}[{n}]={{{data}}};')
        # Embed immutable, literal integer tables only. LLVM module
        # globals representing pointers or mutable state stay unsupported.
        refs={a for i in self.ops for a in i.operands if a.value_kind.name=='global_variable'}
        for v in fn.module.global_variables:
            if v not in refs:
                continue
            match=re.fullmatch(r'\[(\d+) x (?:\[(\d+) x )?(i32|i64)\]\]?',str(v.global_value_type))
            if not match or not re.search(r' = (?:private (?:unnamed_addr )?|internal unnamed_addr addrspace\(1\) )constant ',str(v)):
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
        from . import tables
        self.table_loads,self.casts=tables.discover(self.ops)
        deps={}
        for i in self.ops:
            if i.type.is_pointer:
                xs=list(i.operands)
                if i.opcode=='alloca':
                    spec=re.search(r'alloca \[(\d+) x (float|i32|i64|i8)\],',str(i).replace('double','i64') if self.binary else str(i))
                    if not spec and re.search(r'alloca %struct\.uchar[234],',str(i)):
                        width=int(re.search(r'uchar([234])',str(i))[1])
                        require(self.layouts.get('struct.uchar'+str(width))==('i8',)*width)
                        spec=(None,str(width),'i8')
                    require(i.block==self.blocks[0] and spec and len(xs)==1 and xs[0].is_constant
                            and xs[0].get_constant_value()==1,'Expected static local array')
                    n=int(spec[1])
                    require(n>0 and n*(2 if spec[2]=='i64' else 1)+sum(a*(2 if k=='i64' else 1) for j,(a,k) in self.private.items() if j not in self.constants)<=4096,'Local array limit')
                    slot=len(self.args)+len(self.shared)+len(self.private)
                    self.private[slot]=(n,spec[2])
                    self.allocas.add(i)
                    self.ptr[i]=slot
                    self.declarations.append(f'{_TYPES[spec[2]]} local{slot}[{n}]; bool known{slot}[{n}]={{}};')
                    continue
                if i in self.table_loads or i in self.casts:
                    base=self.casts.get(i,i)
                    deps[i]=[next(iter(base.operands))]
                    continue
                require(i.opcode in ('getelementptr','phi','select'),'Unknown pointer origin')
                deps[i]=xs[:1] if i.opcode=='getelementptr' else xs[1:] if i.opcode=='select' else xs
        for _ in range(len(deps)+1):
            before=len(self.ptr)
            for i,src in deps.items():
                bases={self.ptr[v] for v in src if v in self.ptr}
                if len(bases)>1:
                    if not warps and i.opcode in ('phi','select') and len(src)==2 and all(v in self.ptr for v in src):
                        from .provenance import write_path,update_path
                        path=write_path(self,i,bases)
                        if not path:
                            path=update_path(self,i,bases)
                            if path:
                                self.updates.add(i)
                        if path:
                            self.ptr[i]=self.ptr[src[0]]
                            self.store_choices[i]=tuple(self.ptr[v] for v in src)
                            self.store_paths.update((v,i) for v in path)
                            continue
                        if (i.opcode=='phi' and all(0<=s<len(self.args) and b'readonly' in self.args[s].attributes for s in bases)
                                and all(op.opcode=='load' or (op.opcode=='getelementptr'
                                    and next(iter(op.operands))==i and
                                    all(use.opcode=='load' for use in self.ops if op in use.operands))
                                    for op in self.ops if i in op.operands)):
                            self.ptr[i]=self.ptr[src[0]]
                            self.load_choices[i]=tuple(self.ptr[v] for v in src)
                            continue
                    if (not warps and i.opcode=='phi' and 2<=len(src)<=12
                            and all(v in self.args for v in src)
                            and all(use.opcode=='getelementptr' and
                                re.search(r'%struct\.uchar[234],',str(use)) and
                                all(user.opcode=='call' and list(user.operands)[-1].name=='llvm.memcpy.p0.p0.i64'
                                    and list(user.operands)[1]==use for user in self.ops if use in user.operands)
                                for use in self.ops if i in use.operands)):
                        self.ptr[i]=self.ptr[src[0]]
                        self.pixel_choices[i]=sorted(bases)
                        continue
                    if (not warps and i.opcode=='select' and len(src)==2
                            and (all(0<=s<len(self.args) for s in bases) or bases<=self.constants)
                            and all(use.opcode=='load' or
                                    (use.opcode=='getelementptr' and next(iter(use.operands))==i
                                     and (all(s<len(self.args) and b'readonly' in self.args[s].attributes for s in bases)
                                          or bases<=self.constants and re.search(r' i16, ptr ',str(use)))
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

        for phi in self.pixel_choices:
            self.declarations.append(f'uint source_{self.env[phi]}=0;')
        for op,parents in deps.items():
            if op.opcode=='getelementptr' and parents[0] in self.pixel_choices:
                self.pixel_offsets[op]=parents[0]
        tables.configure(self,deps)
        self.pointer_outputs=tables.pointer_outputs(self)
        # Mixed global buffers allow shared reads or a private writer. Claim
        # each address before reading or writing the staged allocation.
        reads={self.ptr.get(list(i.operands)[0]) for i in self.ops if i.opcode=='load'}
        writes={self.ptr.get(list(i.operands)[-1]) for i in self.ops if i.opcode=='store'}
        self.triton_atomics={}
        if warps:
            from .tile import _STORES as plain_stores, _LOADS as plain_loads, _COPIES
            for inst in self.ops:
                if inst.opcode!='call':
                    continue
                *args,callee=inst.operands
                if callee.value_kind.name!='inline_asm':
                    continue
                asm=cache_asm(callee)
                if asm in atomic_ops.TRITON:
                    method,kind=atomic_ops.TRITON[asm]
                    require(len(args)==3 and _type(args[0])=='ptr addrspace(1)'
                            and _type(args[1])==_type(inst)==kind and _type(args[2])=='i1'
                            and self.ptr.get(args[0]) in range(len(self.args)),
                            'Invalid Triton atomic operands')
                    self.triton_atomics[inst]=method
                elif asm in _COPIES:
                    require(len(args)==3,'Missing Triton tile copy operands')
                    reads.add(self.ptr.get(args[1]))
                elif asm in _STORES or asm in plain_stores:
                    require(len(args)>=2,'Missing Triton store operands')
                    writes.add(self.ptr.get(args[1]))
                elif asm in _LOADS or asm in _ZERO_LOADS or asm in (_HINT_LD,_HINT_OTHER,_HINT_ALL) or asm in plain_loads:
                    index=1 if asm in _LOADS or asm==_HINT_OTHER else 0
                    require(len(args)>index,'Missing Triton load operands')
                    reads.add(self.ptr.get(args[index]))
        # Carry a selected allocation through a common index. Only
        # read-only uses of the resulting address were admitted above.
        for op,src in deps.items():
            if op.opcode=='getelementptr' and src[0] in self.load_choices:
                self.offset_choices[op]=src[0]
                reads.update(self.load_choices[src[0]])
        for choice,slots in self.store_choices.items():
            require(not self.segments)
            if choice in self.updates:
                reads.update(slots)
            else:
                require(not reads.intersection(slots),'Selected stores need write-only outputs')
            writes.update(slots)
            self.declarations.append(f'bool cached_{self.env[choice]}=false;')
        for phi,(_,slot) in self.load_choices.items():
            if phi.opcode=='select' or self.ptr[phi] not in self.shared:
                reads.add(slot)
            else:
                require(slot not in writes,'Mixed load requires a read-only source')
            self.declarations.append(f'bool cached_{self.env[phi]}=false;')
        atomics={self.ptr.get(next(iter(i.operands))) for i in self.ops
                 if i.opcode in ('atomicrmw','cmpxchg')}
        # Wrapping counters cannot satisfy monotonicity or the separate
        # read/write proofs for atomicrmw. Shared memory uses phase stamps.
        counters={self.ptr.get(next(iter(i.operands))) for i in self.ops
                  if i.opcode=='call' and list(i.operands)[-1].name in
                  ('mp_atomic_inc','mp_atomic_dec')}
        require(not ((reads | writes) & counters - self.shared.keys()),
                'Expected exclusive atomic counter storage')
        atomics.update(counters)
        inline={self.ptr[next(iter(inst.operands))] for inst in self.triton_atomics}
        require(not inline.intersection(reads|writes|atomics),
                'Triton atomics require exclusive output storage')
        atomics.update(inline)
        self.byte_outputs={self.ptr.get(list(op.operands)[1]) for op in self.ops
                           if op.opcode=='store' and _type(next(iter(op.operands)))=='i8'}
        self.byte_reads={self.ptr.get(next(iter(op.operands))) for op in self.ops
                         if op.opcode=='load' and _type(op)=='i8'}-writes-atomics
        # LLVM specialization can fold only some of the bitcasts from
        # raw machine loads. Retain one word ABI for read-only inputs
        # used as both i32 and float. Each load bitcasts its own result.
        self.outline_checks=sum(op.opcode=='store' for op in self.ops)>=32
        self.word_reads={self.ptr.get(next(iter(op.operands))) for op in self.ops
                          if op.opcode=='load' and _type(op)=='i32'}-writes-atomics-{None,-1}
        self.records={self.ptr[op] for op in self.ops if op.opcode=='getelementptr'
                      and re.search(r'getelementptr (?:(?:inbounds|nuw|nusw) )*%"?struct\.',str(op))}
        # SASS untyped word loads and stores can share a buffer with a
        # typed floating atomic. Keep the atomic ABI and bitcast payloads.
        self.float_atomics={self.ptr.get(next(iter(op.operands))) for op in self.ops
                            if op.opcode=='atomicrmw' and _type(op)=='float'}
        self.mixed_atomics=(writes & atomics)-self.shared.keys()-{None,-1}
        self.double_add={self.ptr[next(iter(op.operands))] for op in self.ops
                         if op.opcode=='atomicrmw' and _type(op)=='double'}
        self.ordered_wide=atomic_ops.ordered_slots(self)
        require(not self.ordered_wide.intersection(reads|writes|counters),
                'Ordered atomic words require exclusive output storage')
        self.ordered_grid=bool(self.mixed_atomics or self.double_add or self.ordered_wide)
        if self.double_add:
            require(all(0<=s<len(self.args) for s in self.double_add)
                    and all(_type(op)=='double' for op in self.ops if op.opcode in ('atomicrmw','cmpxchg')
                            and self.ptr.get(next(iter(op.operands))) in self.double_add),
                    'Double reductions require a dedicated global allocation')
        if self.ordered_grid:
            # A polling lane cannot assume a different block is resident.
            # Support only programs that make progress in grid order.
            if warps:
                require(self.ordered_wide and atomic_ops.independent_lanes(
                    self,_LOADS.keys() | _ZERO_LOADS.keys() | _STORES.keys()),
                    'Ordered Triton requires independent lanes')
            require(not self.shared and not self.segments
                    and all(re.search(r'@(?:__ballot_sync|__activemask|__any_sync|__all_sync|mp_shuffle_|mp_syncwarp|llvm\.nvvm\.(?:bar|vote|shfl))',str(op)) is None
                            for op in self.ops if op.opcode=='call'),'Mixed atomics with block or warp communication')
        self.monotone={slot for slot in reads & atomics if slot is not None and
                       0<=slot<len(self.args) and slot not in writes and
                       all('atomicrmw umin ptr ' in str(op) for op in self.ops
                           if op.opcode in ('cmpxchg','atomicrmw') and
                           self.ptr.get(next(iter(op.operands)))==slot)}
        self.mixed_atomics-=self.double_add
        self.atomic_reads=(reads & atomics)-writes-self.shared.keys()-{None,-1}-self.double_add
        from .provenance import separate_atomic_reads, clamp_stores
        self.exclusive_reads={j for j in self.atomic_reads if separate_atomic_reads(self,j)}
        self.mixed=(reads & writes)-self.shared.keys()-self.private.keys()-{None,-1}

        self.clamps=clamp_stores(self,self.mixed-self.double_add)
        self.mixed.update(self.double_add)
        from .reduction import snapshots, first_warp_only, replica_limit
        self.first_warp=first_warp_only(self)
        self.live_lanes=32 if self.first_warp else replica_limit(self)
        self.snapshot_slots=snapshots(self)

    def value(self,v):
        require(v not in self.policies,'Opaque cache policy used as data')
        if v in self.env:
            return self.env[v]
        kind=v.value_kind.name
        if self.warps and _type(v).startswith("<"):
            from . import vectors
            if _type(v) in vectors.TYPES:
                return vectors.constant(v)
        if self.warps and _type(v)=='<1 x i32>' and v.is_constant:
            if kind=='constant_aggregate_zero':
                return '0u'
            single=re.fullmatch(r'<1 x i32> (?:splat \(i32 (-?\d+)\)|<i32 (-?\d+)>)',str(v))
            require(single, 'Unsupported one-lane constant')
            return f'{int(single[1] or single[2]) & 0xffffffff}u'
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
            return str(n)+{'i4':'u','i8':'u','i16':'u','i32':'u','i33':'ul','i64':'ul','i1':''}[_type(v)]
        if kind=='constant_fp' and _type(v)=='double':
            if self.binary:
                return str(struct.unpack('<Q',struct.pack('<d',v.get_constant_value()))[0])+'ul'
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
            if i in self.pixel_choices:
                self.code.append(f'source_{self.env[i]}={self.ptr[v]}u;')
            if i in self.load_choices or i in self.store_choices:
                cached=self.ptr[v]==(self.load_choices.get(i) or self.store_choices[i])[0]
                self.code.append(f'cached_{self.env[i]}={int(cached)};')
        self.code.append(f'pc={self.labels[dst]}; continue; }}')

    def memory(self,i,ptr,data=None,*,mask=None,other=None,zero=False,source=None,zero_byte=None):
        if source is None and ptr in self.store_paths:
            choice=self.store_paths[ptr]
            require((data is not None or choice in self.updates) and mask is None and not zero and zero_byte is None)
            a,b=self.store_choices[choice]
            self.code.append(f'if(cached_{self.env[choice]})'+'{')
            self.memory(i,ptr,data,source=a)
            self.code.append('}else{')
            self.memory(i,ptr,data,source=b)
            self.code.append('}')
            return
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
        if self.binary and dtype=='double':dtype='i64'
        require(dtype in ('float','i32','i64','i8',*_SMALL),'Unsupported memory type')
        if slot in self.private:
            n,kind=self.private[slot]
            if write and kind=='i8' and dtype=='i32' and slot not in self.constants and mask is None:
                pos=self.value(ptr)
                self.code.append(f'if(ulong({pos})>={n}ul || ulong({pos})+4ul>{n}ul)'+'{fail(1u);return;}')
                for j in range(4):
                    self.code.append(f'local{slot}[{pos}+{j}]=uchar(uint({self.value(data)})>>{j*8});known{slot}[{pos}+{j}]=true;')
                return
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
            # Shared cells store raw words. PTX may initialize an FP32
            # cell with a bit-identical integer store.
            require((kind==dtype or {kind,dtype}=={'i32','float'}) and mask is None)
            value=self.value(data) if write else self.env[i]
            self.code.extend(access(slot,self.value(ptr),value,_TYPES[dtype],write,n))
            return
        if slot in self.mixed_atomics:
            require(dtype in ('i32','float') and not mask and not zero)
            storage='float' if slot in self.float_atomics else dtype
            require(self.access.setdefault(slot,('atomic',storage))==('atomic',storage))
            off=self.value(ptr)
            self.code.extend(['{',f'ulong pos=ulong({off})/4ul;',f'if(ulong({off})%4ul || pos>=ulong(n{slot}))'+'{fail(1u);return;}'])
            if write:
                cast='as_type<float>' if dtype!=storage else ('int' if dtype=='i32' else 'float')
                self.code.append(f'atomic_store_explicit(b{slot}+pos,{cast}({self.value(data)}),memory_order_relaxed);')
            else:
                load=f'atomic_load_explicit(b{slot}+pos,memory_order_relaxed)'
                if storage!=dtype:
                    load=f'as_type<uint>({load})'
                self.code.append(f'{self.env[i]}={load};')
            self.code.append('}')
            return
        if slot in self.monotone:
            # Concurrent parent chasing observes a relaxed sequence of
            # decreasing unsigned values, not a completed reduction.
            require(not write and mask is None and dtype=='i32' and not self.warps)
            require(self.access.setdefault(slot,('atomic','i32'))==('atomic','i32'))
            off=self.value(ptr)
            self.code.extend(['{',f'ulong pos=ulong({off})/4ul;',
                f'if(ulong({off})%4ul || pos>=ulong(n{slot}))'+'{fail(1u);return;}',
                f'{self.env[i]}=uint(atomic_load_explicit(b{slot}+pos,memory_order_relaxed));','}'])
            return
        if slot in self.atomic_reads:
            # Plain reads of a reduction result can only observe a
            # block-wide barrier on a single threadgroup. Never assume
            # CUDA __syncthreads() can complete a multi-block reduction.
            require(not write and mask is None and dtype in ('float','i32') and not self.warps)
            exclusive=slot in self.exclusive_reads
            require(exclusive or any(op.opcode=='call' and list(op.operands)[-1].name in
                        ('llvm.nvvm.barrier.cta.sync.aligned.all','llvm.nvvm.barrier0')
                        for op in self.ops),'Atomic result read requires a block barrier')
            storage='float' if slot in self.float_atomics else dtype
            cast='as_type<uint>' if dtype!=storage else _TYPES[dtype]
            spec=('atomic',storage)
            require(self.access.setdefault(slot,spec)==spec,'Incompatible atomic load')
            offset=self.value(ptr)
            self.code.extend(['{',f'ulong pos=ulong({offset})/4ul;',
                'if('+('' if exclusive else 'phase<=1u || any(groups!=uint3(1u)) || ')+f'ulong({offset})%4ul || pos>=ulong(n{slot}))'+'{fail(1u);return;}',
                f'{self.env[i]}={cast}(atomic_load_explicit(b{slot}+pos,memory_order_relaxed));','}'])
            return
        kind='inout' if slot in self.mixed else 'write' if write else 'read'
        abi=dtype if dtype=='i64' or mask is None and not zero and dtype!='i16' else ('half' if dtype=='i16' else 'float')
        if (not self.warps and kind=='write' and dtype=='float' and mask is None
                and re.search(r'getelementptr (?:(?:inbounds|nuw|nusw) )*i32,',str(ptr))):
            # Clang folds __float_as_int into a float store through an opaque
            # pointer. Require agreement between the offset and scalar alias
            # metadata before recovering the original int buffer contract.
            tag=re.search(r'!tbaa !(\d+)\b',str(i))
            if tag:
                if not hasattr(self,'integer_tags'):
                    text=str(i.module)
                    ints=set(re.findall(r'^!(\d+) = !\{!"int",',text,re.M))
                    self.integer_tags={key for key,base in re.findall(
                        r'^!(\d+) = !\{!(\d+), !\2, i64 0\}$',text,re.M) if base in ints}
                if tag[1] in self.integer_tags:
                    abi='i32'
        if not self.warps and kind=='read' and mask is None and dtype in ('float','i32'):
            if slot in self.byte_reads:
                # Explicit little-endian packet read, never a pointer cast.
                require(self.access.setdefault(slot,('read','i8'))==('read','i8'))
                offset=self.value(ptr)
                self.code.extend(['{',f'ulong pos=ulong({offset});',
                    f'if(pos%4ul || pos>=ulong(n{slot}) || ulong(n{slot})-pos<4ul)'+'{fail(1u);return;}',
                    f'uint bits=uint(b{slot}[pos])|(uint(b{slot}[pos+1])<<8)|(uint(b{slot}[pos+2])<<16)|(uint(b{slot}[pos+3])<<24);',
                    f'{self.env[i]}=as_type<{_TYPES[dtype]}>(bits);','}'])
                return
            if slot in self.word_reads:
                abi='i32'
            elif slot in self.records and any(_type(op)=='i32' and op.opcode=='load'
                    and self.ptr.get(next(iter(op.operands)))==slot for op in self.ops):
                abi='i32'
        if self.tables and kind=='write' and dtype=='i32' and any(
                op.opcode=='store' and _type(next(iter(op.operands)))=='float'
                and self.ptr.get(list(op.operands)[1])==slot for op in self.ops):
            abi='float'
        if slot in self.snapshot_slots and dtype=='i32':
            abi='float'
        pair=kind=='inout' and slot in self.records and dtype=='i64' and not write and mask is None
        if pair:
            abi='float'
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
        if pair:
            emit('for(uint part=0;part<2u;part++)'+'{')
            idx=f'(ulong({offset})/4ul+part)'
        # In heavily unrolled kernels, repeating the full ownership
        # branch at every store can dominate Metal compilation time.
        outlined=self.outline_checks and write and kind=='write'
        if outlined:
            owner='1u+lane.x+size.x*(lane.y+size.y*(lane.z+size.z*(group_id.x+groups.x*(group_id.y+groups.y*group_id.z))))'
            emit(f'if(!mp_claim(seen{slot},errors,ulong({offset}),{size}ul,n{slot},{owner}))return;')
        else:
            emit(f'if(ulong({offset})%{size}ul || {idx}>=ulong(n{slot}))'+'{fail(1u); return;}')
        if not outlined and (write or kind=='inout'):
            emit('{uint owner=1u+lane.x+size.x*(lane.y+size.y*(lane.z+size.z*(group_id.x+groups.x*(group_id.y+groups.y*group_id.z))));')
            if slot in self.snapshot_slots:
                require(kind=='inout' and dtype=='i32')
                emit('uint group=1u+group_id.x+groups.x*(group_id.y+groups.y*group_id.z);')
                emit(f'uint old=atomic_fetch_max_explicit(&seen{slot}[{idx}],group,memory_order_relaxed);')
                emit('if(old && old!=group){fail(2u);return;}')
                if write:
                    emit(f'if(atomic_exchange_explicit(&seen{slot}[n{slot}+{idx}],owner,memory_order_relaxed))'+'{fail(2u);return;}')
                emit('}')
            elif kind=='inout':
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
        if dtype=='i32' or abi=='i32':
            emit(f'#ifdef MP_TEMP_{slot}')
            if write:
                emit(f'b{slot}[n{slot}+{idx}]=1u;')
            else:
                emit(f'if(!b{slot}[n{slot}+{idx}])'+'{fail(256u); return;}')
            emit('#endif')
        if pair:
            emit(f'{self.env[i]}=(part ? {self.env[i]} : 0ul)|(ulong(b{slot}[{idx}])<<(part*32u));'+'}')
            return
        if write and dtype in ('i8','i16'):
            emit(f'b{slot}[{idx}]={bits}({self.value(data)});')
        elif write:
            emit(f'b{slot}[{idx}]=as_type<{bits}>({self.value(data)});')
        else:
            pos=f'n{slot}+{idx}' if slot in self.snapshot_slots else idx
            emit(f'{self.env[i]}=as_type<{_TYPES[dtype]}>(b{slot}[{pos}]);')
        if mask is not None:
            emit('}')
            if not write:
                emit(f'else {self.env[i]}={"0u" if zero else self.value(other)};')

    def atomic(self,i,ptr,data,compare=None):
        slot=self.ptr[ptr]
        require(slot not in self.private,'Local atomics are unsupported')
        dtype=_type(i)
        method=atomic_ops.method(i,self.triton_atomics)
        relaxed=i in self.triton_atomics or ' monotonic,' in str(i)
        if dtype=='double':
            # A single physical invocation executes the bounded grid.
            # Reserve a tag unreachable by real lane IDs. It rejects an
            # ordinary read/write racing a reduction in either order.
            require(self.ordered_grid and self.binary and slot in self.double_add
                    and method=='fadd' and relaxed
                    and self.access.setdefault(slot,('inout','i64'))==('inout','i64'))
            addr=self.value(ptr)
            old=self.env[i]
            addend=self.value(data)
            self.code.extend(['{',f'ulong pos=ulong({addr});',
                f'if(pos%8ul || pos/8ul>=ulong(n{slot}))'+'{fail(1u);return;}',
                'pos/=8ul;',
                f'uint prior=atomic_exchange_explicit(seen{slot}+pos,0xffffffffu,memory_order_relaxed);',
                'if(prior && prior!=0xffffffffu){fail(2u);return;}',
                f'{old}=b{slot}[pos];',
                f'b{slot}[pos]=mp_pack(mp_combine(mp_unpack({old},errors),mp_unpack({addend},errors)),errors);','}'])
            return
        if dtype=='{ i64, i1 }':
            # Atomic insertion into a sentinel-initialized table. A key
            # must fit one unsigned word. Preserve the all-ones sentinel.
            expected=list(i.operands)[1]
            require(0<=slot<len(self.args) and expected.is_constant and
                    expected.get_constant_value()==2**64-1 and 'cmpxchg ptr ' in str(i)
                    and ' monotonic monotonic,' in str(i)
                    and self.reductions.setdefault(slot,'insert')=='insert'
                    and self.access.setdefault(slot,('atomic','i64'))==('atomic','i64'),
                    'Expected insert-only int64 CAS with -1 sentinel')
            off=self.value(ptr)
            self.code.extend(['{',f'ulong pos=ulong({off})/8ul, key={self.value(data)};',
                f'if(ulong({off})%8ul || pos>=ulong(n{slot}) || key>=0xfffffffful)'+'{fail(4u);return;}',
                f'device atomic_uint* cell=b{slot}+2ul*pos;',
                'uint observed=0xffffffffu; bool won=false;',
                'for(uint attempt=0;attempt<4096;attempt++){',
                'won=atomic_compare_exchange_weak_explicit(cell,&observed,uint(key),memory_order_relaxed,memory_order_relaxed);',
                'if(won || observed!=0xffffffffu)break;}',
                'if(won)atomic_store_explicit(cell+1,0u,memory_order_relaxed);',
                'else if(observed==0xffffffffu){fail(8u);return;}',
                f'{self.env[i]}=ulong2(won ? ~0ul : ulong(observed),ulong(won));','}'])
            return
        if dtype=='i64':
            if slot in self.ordered_wide:
                require(self.ordered_grid and relaxed and method in ('add','xor','and','or','umin','umax','xchg')
                        and self.reductions.setdefault(slot,method)==method
                        and self.access.setdefault(slot,('atomic','i64'))==('atomic','i64'),
                        'Expected one relaxed wide update per allocation')
                self.code.extend(atomic_ops.ordered_update(
                    slot,self.value(ptr),self.value(data),self.env[i],method))
                return
            if method in ('umax','umin') and relaxed and not any(i in x.operands for x in self.ops):
                off=self.value(ptr)
                value=self.value(data)
                require(self.reductions.setdefault(slot,method)==method)
                if slot in self.shared:
                    # A shared maximum confined to the low word cannot
                    # beat a value with a nonzero high word.
                    from .shared import atomic
                    n,kind=self.shared[slot]
                    require(n and kind=='i64' and not self.warps and method=='umax')
                    self.code.append('{'+f'if(ulong({value})>0xfffffffful)'+'{fail(4u);return;}')
                    self.code += [f'if(ulong({off})>={n}ul)'+'{fail(1u);return;}','uint hi,discard;']
                    self.code.extend(atomic(slot,f'(2ul*ulong({off})+1ul)','0u','hi','umax',n*2))
                    self.code.extend(atomic(slot,f'(2ul*ulong({off}))',f'(hi ? 0u : uint({value}))','discard','umax',n*2))
                else:
                    # Metal exposes non-fetching device min/max on atomic_ulong.
                    # Returning the previous value uses the ordered path above.
                    require(0<=slot<len(self.args) and self.access.setdefault(slot,('atomic','i64'))==('atomic','i64'))
                    self.code.extend(['{',f'ulong pos=ulong({off})/8ul;',
                        f'if(ulong({off})%8ul || pos>=ulong(n{slot}))'+'{fail(1u);return;}',
                        f'device atomic_ulong* cell=reinterpret_cast<device atomic_ulong*>(b{slot})+pos;',
                        f'atomic_{method[1:]}_explicit(cell,ulong({value}),memory_order_relaxed);'])
                self.code.append('}')
                return
            if slot in self.shared:
                from .shared import atomic
                n,kind=self.shared[slot]
                require(n and kind=='i64' and method in ('xor','add','or','and')
                        and self.reductions.setdefault(slot,method)==method
                        and relaxed and not any(i in x.operands for x in self.ops),
                        'Expected a single shared reduction')
                offset=self.value(ptr)
                self.code.append(f'if(ulong({offset})>={n}ul)'+'{fail(1u);return;}')
                self.code.append('{uint discarded;')
                for j in (0,1):
                    term=f'uint(({self.value(data)})>>{32*j})'
                    if j and method=='add':
                        term+=f'+uint(discarded>~uint({self.value(data)}))'
                    self.code.extend(atomic(slot,f'(2ul*ulong({offset})+{j}ul)',
                        term,'discarded',method,n*2))
                self.code.append('}')
                return
            if (method=='add' and relaxed
                    and data.is_constant and data.get_constant_value()==1 and 0<=slot<len(self.args)
                    and any(i in x.operands for x in self.ops)):
                # Reservation counters need a unique old value. Only the
                # low word changes on successful launches. On wrap reject
                # and discard every staged destination, including tickets.
                require(self.reductions.setdefault(slot,'ticket')=='ticket'
                        and self.access.setdefault(slot,('atomic','i64'))==('atomic','i64'),
                        'Mixed 64-bit counter operations')
                from .atomic import read_word
                off=self.value(ptr)
                self.code.extend(['{',f'ulong pos=ulong({off})/8ul;',
                    f'if(ulong({off})%8ul || pos>=ulong(n{slot}))'+'{fail(1u);return;}',
                    f'device atomic_uint* words=b{slot}+2ul*pos;',
                    'uint lo=atomic_fetch_add_explicit(words,1u,memory_order_relaxed);',
                    'if(lo==0xffffffffu){fail(4u);return;}',
                    f'uint hi={read_word("words+1")};',
                    f'{self.env[i]}=(ulong(hi)<<32)|lo;', '}'])
                return
            # A pure reduction never observes the intermediate value. Split a
            # 64-bit update into low/high atomics. Bitwise halves are independent.
            # Only addition propagates a carry from the low word.
            require(method in ('add','xor','or','and') and relaxed
                    and 0<=slot<len(self.args) and not any(i in x.operands for x in self.ops)
                    and self.reductions.setdefault(slot,method)==method
                    and self.access.setdefault(slot,('atomic','i64'))==('atomic','i64'),
                    'Expected a write-only 64-bit reduction')
            off=self.value(ptr)
            value=self.value(data)
            self.code.extend(['{',f'ulong pos=ulong({off})/8ul;',
                f'if(ulong({off})%8ul || pos>=ulong(n{slot}))'+'{fail(1u);return;}',
                f'device atomic_uint* words=b{slot}+2ul*pos;',
                f'uint lo=uint({value}), hi=uint(({value})>>32);',
                f'uint old=atomic_fetch_{method}_explicit(words,lo,memory_order_relaxed);'])
            if method=='add':
                self.code.append('hi+=uint(old+lo<old);')
            self.code.extend([f'atomic_fetch_{method}_explicit(words+1,hi,memory_order_relaxed);','}'])
            return
        if compare is not None:
            require(dtype=='{ i32, i1 }' and 'cmpxchg ptr ' in str(i)
                    and ' monotonic monotonic,' in str(i),'Expected a strong relaxed int32 CAS')
            dtype='i32'
            method='cas'
        else:
            require(method and relaxed
                    and dtype in (('float','half') if method=='fadd' else ('i32',)),
                    'Expected relaxed scalar atomics')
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
            'and':'fetch_and','or':'fetch_or','xor':'fetch_xor'}[method]
        if dtype=='i32':
            value=f'int({value})'
        self.code.append(f'{self.env[i]}=atomic_{op}_explicit(b{slot}+{idx},{value},memory_order_relaxed);')

    def permute_bytes(self,i,args):
        require(len(args)==3 and _type(i)=='i32' and all(_type(a)=='i32' for a in args))
        a,b,selector=map(self.value,args)
        # PTX uses bit 3 of each selector to replicate the sign bit.
        # CUDA __byte_perm clears those bits before reaching this op.
        parts=[]
        for j in range(4):
            sel=f'(uint({selector})>>{4*j}u)'
            word=f'(({sel}&4u) ? uint({b}) : uint({a}))'
            byte=f'(({word}>>(({sel}&3u)*8u))&255u)'
            parts.append(f'((({sel}&8u) ? 255u*({byte}>>7u) : {byte})<<{8*j}u)')
        return '('+'|'.join(parts)+')'

    def funnel(self,i,args,direction,mode):
        require(len(args)==3 and _type(i)=='i32' and all(_type(a)=='i32' for a in args))
        lo,hi,s=map(self.value,args)
        word=f'((ulong(uint({hi}))<<32ul)|ulong(uint({lo})))'
        # Widen first so that clamping to 32 cannot shift by the word width.
        n=f'min(uint({s}),32u)' if mode=='clamp' else f'(uint({s})&31u)'
        return f'uint(({word}<<{n})>>32ul)' if direction=='l' else f'uint({word}>>{n})'

    def call(self,i,args):
        callee=args.pop()
        if callee.value_kind.name=='inline_asm':
            from . import tile
            if self.warps and tile.intrinsic(self,i,str(callee),args):
                return
            if i in self.triton_atomics:
                ptr,data,mask=args
                self.code.append(f'if({self.value(mask)})'+'{')
                self.atomic(i,ptr,data)
                self.code.append('}else{'+f'{self.env[i]}=0;'+'}')
                return
            asm=cache_asm(callee)
            if self.warps and asm==_POLICY:
                require(not args and _type(i)=='i64')
                self.policies.add(i)
                return
            if asm=='ptr asm "cvt.f32.f16 $0, $1;", "=f,h"':
                require(len(args)==1 and _type(i)=='float' and _type(args[0])=='i16')
                return f'float(as_type<half>(ushort({self.value(args[0])})))'
            if re.fullmatch(r'ptr asm(?: sideeffect)? "prmt\.b32 \$0, *\$1, *\$2, *\$3;", "=r,r,r,r"',asm):
                return self.permute_bytes(i,args)
            shift=re.fullmatch(r'ptr asm(?: sideeffect)? "shf\.([lr])\.(wrap|clamp)\.b32 \$0, *\$1, *\$2, *\$3;", "=r,r,r,r"',asm)
            if shift:
                return self.funnel(i,args,shift[1],shift[2])
            binary=re.fullmatch(r'ptr asm sideeffect "(add|sub|mul|div)\.rn\.f32 \$0, \$1, \$2;", "=f,f,f"',asm)
            if binary:
                require(len(args)==2 and _type(i)=='float' and all(_type(a)=='float' for a in args))
                op={'add':'+','sub':'-','mul':'*','div':'/'}[binary[1]]
                return f'({self.value(args[0])}{op}{self.value(args[1])})'
            require(self.warps,'Unsupported assembly')
            if asm=='ptr asm "rcp.approx.ftz.f32 $0,$1;", "=f,f"':
                require(len(args)==1 and _type(i)==_type(args[0])=='float')
                x=self.value(args[0])
                # Preserve signed zero on both sides of the FTZ reciprocal.
                self.code.append(f'float {self.env[i]}_x=abs({x})<FLT_MIN ? copysign(0.f,{x}) : {x};')
                self.code.append(f'float {self.env[i]}_r=1.f/{self.env[i]}_x;')
                r=self.env[i]+'_r'
                return f'(abs({r})<FLT_MIN ? copysign(0.f,{r}) : {r})'
            if asm in (_HINT_OTHER,_HINT_ALL):
                masked=asm==_HINT_OTHER
                require(len(args)==(4 if masked else 2) and _type(i)=='i32')
                ptr,policy=args[1:3] if masked else args
                require(policy in self.policies and _type(ptr)=='ptr addrspace(1)',
                        'Unknown cache policy or address space')
                if masked:
                    require(_type(args[0])=='i32' and _type(args[-1])=='i1')
                    return self.memory(i,ptr,mask=args[-1],other=args[0])
                return self.memory(i,ptr,zero=True)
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
        if self.warps and fn in ('llvm.nvvm.cp.async.commit.group','llvm.nvvm.cp.async.wait.group'):
            require(self.capacity and _type(i)=='void')
            if fn.endswith('wait.group'):
                require(len(args)==1 and _type(args[0])=='i32' and args[0].is_constant
                        and args[0].get_constant_value() in range(8),'Invalid tile group count')
            else:
                require(not args)
            return
        if fn=='llvm.umul.with.overflow.i32':
            require(_type(i)=='{ i32, i1 }' and len(args)==2 and all(_type(a)=='i32' for a in args))
            product=f'(ulong({self.value(args[0])})*ulong({self.value(args[1])}))'
            return f'uint2(uint({product}),uint({product}>0xfffffffful))'
        if fn in ('mp_atomic_inc','mp_atomic_dec'):
            from .shared import atomic, counter_update
            require(len(args)==2 and _type(args[1])==_type(i)=='i32'
                    and _type(args[0])=='ptr' and not self.warps)
            slot=self.ptr.get(args[0])
            require(slot is not None and slot not in self.private)
            off=self.value(args[0])
            limit=self.value(args[1])
            method=fn[-3:]
            if self.guard_exit:
                self.code.append('touched=true;')
            if slot in self.shared:
                n,kind=self.shared[slot]
                require(kind=='i32','Shared counter type mismatch')
                self.code.extend(atomic(slot,off,limit,self.env[i],method,n))
            else:
                require(0<=slot<len(self.args) and
                        self.access.setdefault(slot,('atomic','i32'))==('atomic','i32'),
                        'Expected exclusive atomic counter storage')
                self.code.extend(['{',f'ulong pos=ulong({off});',
                    f'if(pos%4ul || pos/4ul>=ulong(n{slot}))'+'{fail(1u);return;}',
                    f'auto cell=reinterpret_cast<device atomic_uint*>(b{slot})+pos/4ul;',
                    *counter_update('cell',limit,self.env[i],method),'}'])
            return
        if fn=='mp_exchange_float':
            require(len(args)==2 and _type(args[1])==_type(i)=='float' and not self.warps)
            slot=self.ptr.get(args[0])
            require(slot is not None and 0<=slot<len(self.args)
                    and self.access.setdefault(slot,('atomic','float'))==('atomic','float'))
            off=self.value(args[0])
            self.code.append(f'if(ulong({off})%4ul || ulong({off})/4ul>=ulong(n{slot}))'+'{fail(1u);return;}')
            return f'atomic_exchange_explicit(&b{slot}[ulong({off})/4ul],{self.value(args[1])},memory_order_relaxed)'
        if self.binary and fn.startswith('mp_') and fn.endswith('_double'):
            from .binary64 import ELEMENTARY
            if fn in ELEMENTARY:
                func=ELEMENTARY[fn]
                if func in ('isinf','isfinite','isnan'):
                    require(len(args)==1 and _type(i)=='i1' and _type(args[0])=='double')
                    op={'isinf':'==','isfinite':'<','isnan':'>'}[func]
                    return f'(({self.value(args[0])}&0x7ffffffffffffffful){op}0x7ff0000000000000ul)'
                require(len(args)==(2 if func=='pow' else 1) and _type(i)=='double' and all(_type(a)=='double' for a in args))
                self.elementary=True
                operands=','.join(map(self.value,args))
                if func=='fabs':func='abs'
                return f'mp_{func}64({operands},errors)'
        if self.binary and fn=='mp_sqrt_double':
            require(len(args)==1 and _type(args[0])==_type(i)=='double')
            return f'mp_sqrt64({self.value(args[0])},errors)'
        if self.wide and not self.ordered and fn in ('llvm.minnum.f64','llvm.maxnum.f64'):
            require(_type(i)=='double' and len(args)==2 and all(_type(a)=='double' for a in args))
            a,b=map(self.value,args)
            op='<' if fn=='llvm.minnum.f64' else '>'
            return f'((({a}).x{op}({b}).x || (({a}).x==({b}).x && ({a}).y{op}({b}).y)) ? {a} : {b})'
        if self.binary and fn in ('llvm.minnum.f64','llvm.maxnum.f64'):
            require(_type(i)=='double' and len(args)==2 and all(_type(a)=='double' for a in args))
            a,b=map(self.value,args)
            # The only distinct tied words are signed zeros. OR picks
            # -0 for minimum, AND picks +0 for maximum.
            cmp,join=('<','|') if fn=='llvm.minnum.f64' else ('>','&')
            x,y=f'mp_order64({a},errors)',f'mp_order64({b},errors)'
            return f'({x}=={y} ? ({a}{join}{b}) : ({x}{cmp}{y} ? {a} : {b}))'
        if self.binary and fn=='mp_mul_up_double':
            require(_type(i)=='double' and len(args)==2 and all(_type(a)=='double' for a in args))
            x,y=(f'mp_unpack({self.value(a)},errors)' for a in args)
            return f'mp_pack(mp_product({x},{y}),errors,true)'
        if self.binary and fn=='llvm.fma.f64':
            require(_type(i)=='double' and len(args)==3 and all(_type(a)=='double' for a in args))
            x,y,z=(f'mp_unpack({self.value(a)},errors)' for a in args)
            return f'mp_pack(mp_combine(mp_product({x},{y}),{z}),errors)'
        if fn=='__threadfence':
            require(self.ordered_grid and not args and _type(i)=='void','A fence requires ordered execution')
            # No other physical thread can access these staged buffers.
            return
        if fn=='mp_sample_linear':
            from .textures import sample
            return sample(self,i,args)
        if fn in ('mp_wide_sin','mp_wide_cos'):
            require(self.wide and len(args)==1 and _type(args[0])=='double' and _type(i)=='float')
            x=self.value(args[0])
            self.code.append(f'if(abs(({x}).x)>0x1p20f)'+'{fail(128u);return;}')
            s,c=f'precise::sin(({x}).x)',f'precise::cos(({x}).x)'
            sl,cl=f'precise::sin(({x}).y)',f'precise::cos(({x}).y)'
            return f'({s}*{cl}+{c}*{sl})' if fn=='mp_wide_sin' else f'({c}*{cl}-{s}*{sl})'
        if fn=='mp_assert':
            require(len(args)==1 and _type(args[0])=='i32')
            self.code.append(f'if(!({self.value(args[0])}))'+'{fail(512u);return;}')
            return
        if fn=='mp_syncwarp':
            # One block of at most 32 lanes can rendezvous at a checked block
            # barrier only when every live lane names the whole launch mask.
            require(len(args)==1 and _type(args[0])=='i32')
            mask=self.value(args[0])
            self.code.append('{uint participants=size.x*size.y*size.z;')
            self.code.append('if(participants>32u || uint('+mask+')!=(0xffffffffu>>(32u-participants))){fail(64u);return;}}')
            self.barrier()
            return
        if fn in ('mp_sinpi','mp_cospi'):
            require(len(args)==1 and _type(i)==_type(args[0])=='float')
            return f'{fn[3:]}({self.value(args[0])})'
        if fn=='fmodf':
            require(len(args)==2 and _type(i)=='float' and all(_type(a)=='float' for a in args))
            return f'fmod({self.value(args[0])},{self.value(args[1])})'
        if fn=='expm1f':
            from .float_math import expm1
            require(len(args)==1 and _type(i)==_type(args[0])=='float')
            return expm1(self.value(args[0]))
        if fn in ('atan2f','atanf','tanf','asinf','acosf','sinhf','coshf','asinhf','acoshf','atanhf'):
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
        if fn=='llvm.fptoui.sat.i32.f32':
            require(len(args)==1 and _type(args[0])=='float' and _type(i)=='i32')
            x=self.value(args[0])
            return f'(!({x}>0.f) ? 0u : ({x}>=0x1p32f ? 0xffffffffu : uint({x})))'
        if fn=='llvm.fptosi.sat.i32.f32':
            require(len(args)==1 and _type(args[0])=='float' and _type(i)=='i32')
            x=self.value(args[0])
            return f'(isnan({x}) ? 0u : ({x}>=0x1p31f ? 0x7fffffffu : ({x}<=-0x1p31f ? 0x80000000u : uint(int({x})))))'
        if fn=='llvm.nvvm.rcp.approx.ftz.f':
            require(len(args)==1 and _type(args[0])==_type(i)=='float')
            return f'mp_flush(1.f/mp_flush({self.value(args[0])}))'
        if fn in ('llvm.nvvm.saturate.f','llvm.nvvm.saturate.ftz.f'):
            require(len(args)==1 and _type(args[0])==_type(i)=='float')
            x=self.value(args[0])
            if '.ftz.' in fn:
                x=f'mp_flush({x})'
            return f'(isnan({x}) ? 0.f : clamp({x},0.f,1.f))'
        if fn in ('llvm.nvvm.f2i.rn.ftz','llvm.nvvm.f2i.rn'):
            require(len(args)==1 and _type(args[0])=='float' and _type(i)=='i32')
            x=self.value(args[0])
            # Flushing subnormals cannot change the rounded integer.
            return (f'(isnan({x}) ? 0u : ({x})>=0x1p31f ? 0x7fffffffu : '
                    f'({x})<=-0x1p31f ? 0x80000000u : uint(int(rint({x}))))')
        if fn=='llvm.nvvm.mul.rn.ftz.f':
            require(len(args)==2 and all(_type(a)=='float' for a in args) and _type(i)=='float')
            self.directed=True
            x,y=map(self.value,args)
            return f'mp_flush(mp_mul_rn(mp_flush({x}),mp_flush({y})))'
        if fn=='llvm.nvvm.mul.rn.f':
            require(len(args)==2 and all(_type(a)=='float' for a in args) and _type(i)=='float')
            self.directed=True
            x,y=map(self.value,args)
            return f'mp_mul_rn({x},{y})'
        if fn in ('llvm.nvvm.fma.rm.f','llvm.nvvm.fma.rp.f','llvm.nvvm.fma.rz.f'):
            require(len(args)==3 and all(_type(a)=='float' for a in args) and _type(i)=='float')
            self.directed=True
            mode={'rz':0,'rm':1,'rp':2}[fn.split('.')[3]]
            x,y,z=map(self.value,args)
            return f'mp_directed_fma({x},{y},{z},{mode}u)'
        if fn=='llvm.nvvm.fma.rm.ftz.f':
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
            self.ex2_ftz |= not fused
            op='fma' if fused else 'mp_ex2_ftz'
            return flush(op+'('+','.join(flush(self.value(t)) for t in args)+')')
        if fn in ('llvm.nvvm.ex2.approx.f32', 'llvm.nvvm.ex2.approx.f'):
            require(len(args)==1 and _type(i)==_type(args[0])=='float')
            return f'precise::exp2({self.value(args[0])})'
        if fn=='llvm.nvvm.div.full':
            require(len(args)==2 and all(_type(t)=='float' for t in args))
            return f'({self.value(args[0])}/{self.value(args[1])})'
        if fn=='__nvvm_reflect' and len(args)==1 and args[0].value_kind.name=='global_variable':
            if r'constant [17 x i8] c"__CUDA_PREC_SQRT\00"' in str(args[0]):
                return '1u'
        if fn=='llvm.copysign.f32':
            require(len(args)==2 and all(_type(a)=='float' for a in args))
            return f'copysign({self.value(args[0])},{self.value(args[1])})'
        if self.warps or fn=="llvm.nvvm.add.rz.f":
            from . import reduction
            result=reduction.intrinsic(self,fn,i,args)
            if result is not None:
                return result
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
        shift=re.fullmatch(r'mp_funnel_([lr])_(wrap|clamp)',fn)
        if shift:
            return self.funnel(i,args,shift[1],shift[2])
        if fn=='mp_prmt':
            return self.permute_bytes(i,args)
        dot = re.fullmatch(r'mp_(?:dp4a|dp2a_(lo|hi))_([su])([su])', fn)
        if dot:
            require(len(args)==3 and _type(i)=='i32' and all(_type(a)=='i32' for a in args))
            a,b,c = map(self.value,args)
            def lanes(value, sign, kind):
                if sign == 'u':
                    kind = 'u' + kind
                return f'as_type<{kind}>(uint({value}))'
            left = lanes(a, dot[2], 'short2' if dot[1] else 'char4')
            right = lanes(b, dot[3], 'char4')
            # DP2A always uses both halfwords, selecting one pair of bytes.
            # The product sum fits in int. Only the accumulator can wrap.
            pairs = {None: 'xyzw', 'lo': 'xy', 'hi': 'zw'}[dot[1]]
            parts = '+'.join(f'int({left}.{k})*int({right}.{j})'
                             for k, j in zip('xyzw', pairs))
            return f'(uint({c})+uint({parts}))'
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
            self.code.append('if(delta>31u){fail(64u);return;}' if shuffle[1]!='idx' else '')
            if shuffle[1]=='xor':
                # CUDA 12.6 section 7.22.2 allows reads from earlier width groups.
                self.code.append(f'uint target_lane=local_src<warp_lane-sub+{width}u ? local_src : warp_lane;')
            else:
                self.code.append(f'uint target_lane=local_src<{width}u ? warp_lane-sub+local_src : warp_lane;')
            self.code.append('if(!(active_bits&(1u<<target_lane))){fail(64u);return;}')
            self.code.append(f'{self.env[i]}=simd_shuffle({v},ushort(target_lane));'+'}')
            return
        nv_shuffle=re.fullmatch(r'llvm\.nvvm\.shfl\.sync\.(up|down|idx|bfly)\.i32',fn)
        if nv_shuffle:
            mode=nv_shuffle[1]
            require(self.warps and len(args)==4 and _type(i)=='i32'
                    and all(_type(v)=='i32' for v in args)
                    and all(args[j].value_kind.name=='constant_int' for j in (0,2,3))
                    and args[0].get_constant_value()==0xffffffff
                    and args[3].get_constant_value()==(0 if mode=='up' else 31)
                    and args[2].get_constant_value()<32, 'Only convergent full-warp shuffles')
            if len(self.blocks)>1:
                self.code.append('if(simd_sum(1u)!=32u){fail(64u);return;}')
            delta=args[2].get_constant_value()
            value=self.value(args[1])
            if mode=='bfly':
                return f'simd_shuffle_xor({value},ushort({delta}))'
            # Outside the clamp the source is the calling lane itself.
            # The Triton launcher requires 1D threadgroups of 32 * warps.
            lane='(lane.x%32u)'
            dest={'idx':f'{delta}u','up':f'{lane}-{delta}u','down':f'{lane}+{delta}u'}[mode]
            return f'simd_shuffle({value},ushort(({dest})<32u ? ({dest}):{lane}))'
        if fn=='llvm.fmuladd.f32':
            require(len(args)==3 and _type(i)=='float' and all(_type(v)=='float' for v in args))
            return 'fma('+','.join(map(self.value,args))+')'
        reg=re.fullmatch(r'llvm\.nvvm\.read\.ptx\.sreg\.(tid|ctaid|ntid|nctaid)\.([xyz])',fn)
        if reg:
            return f'{_BUILTIN[reg[1]]}.{reg[2]}'
        math=re.fullmatch(r'llvm\.([a-z0-9]+)\.f32',fn)
        if fn=='llvm.pow.f32' and len(args)==2 and args[1].value_kind.name=='constant_fp':
            # Metal pow has a restricted domain for negative bases.
            power=args[1].get_constant_value()
            if power in (2.,3.,4.):
                return '('+'*'.join([self.value(args[0])]*int(power))+')'
        if fn=='llvm.exp.f32':
            # Metal exp flushes subnormals. Shift the argument exactly by 64
            # and round in units of 2^-149 before constructing the float bits.
            x=self.value(args[0])
            return (f'(({x})<=-87.33655f ? as_type<float>(uint(rint('
                    f'precise::exp(({x})+64.f)*1.1445176965361171e17f))) : precise::exp({x}))')
        if math and math[1] in _MATH:
            return f'{_MATH[math[1]]}('+','.join(map(self.value,args))+')'
        if fn in ('llvm.fshl.i64','llvm.fshr.i64'):
            require(len(args)==3 and all(_type(a)=='i64' for a in args) and _type(i)=='i64')
            a,b,c=map(self.value,args)
            # The concatenation is 128 bits. Mask both shift counts so the
            # unused half is well-defined even at multiples of 64.
            shift=f'(uint({c})&63u)'
            other=f'((64u-{shift})&63u)'
            left=fn=='llvm.fshl.i64'
            hi,lo=(shift,other) if left else (other,shift)
            return f'({shift}==0u ? ulong({a if left else b}) : ((ulong({a})<<{hi})|(ulong({b})>>{lo})))'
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
            from .transfers import transfer
            if self.ptr.get(args[0]) in self.shared:
                from .transfers import vector_fill
                return vector_fill(self,*args)
            if transfer(self,i,*args):
                return
            dst,src,length,volatile,_=args
            if (args[-1].name=='llvm.memcpy.p0.p0.i64' and (src in self.allocas or dst in self.allocas)
                    and length.is_constant and length.get_constant_value() in (2,3,4)
                    and volatile.is_constant and not volatile.get_constant_value()):
                local,remote=(dst,src) if dst in self.allocas else (src,dst)
                slot=self.ptr[local]
                count=length.get_constant_value()
                if self.private[slot]==(count,'i8') and 0<=self.ptr[remote]<len(self.args):
                    require(not self.warps and not self.segments and remote not in self.load_choices
                            and remote not in self.offset_choices)
                    read=local==dst
                    phi=self.pixel_offsets.get(remote)
                    sources=self.pixel_choices[phi] if phi is not None else [self.ptr[remote]]
                    require(read or phi is None)
                    for j in sources:
                        spec=('read' if read else 'write','i8')
                        require(self.access.setdefault(j,spec)==spec)
                        if phi is not None:out(f'if(source_{self.env[phi]}=={j}u)')
                        out('{'+f'ulong base=ulong({self.value(remote)});')
                        out(f'if(base>=ulong(n{j}) || base+{count}ul>ulong(n{j}))'+'{fail(1u);return;}')
                        out(f'for(uint q=0;q<{count}u;q++)'+'{')
                        if read:
                            out(f'local{slot}[q]=b{j}[base+q];known{slot}[q]=true;')
                        else:
                            out(f'if(!known{slot}[q])'+'{fail(256u);return;}')
                            out('uint owner=1u+lane.x+size.x*(lane.y+size.y*(lane.z+size.z*(group_id.x+groups.x*(group_id.y+groups.y*group_id.z))));')
                            out(f'uint prev=atomic_fetch_max_explicit(&seen{j}[base+q],owner,memory_order_relaxed);')
                            out('if(prev && prev!=owner){fail(2u);return;}')
                            out(f'b{j}[base+q]=local{slot}[q];')
                        out('}}')
                    return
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
            kind=_type(args[0])
            suffix='ul' if kind=='i64' else 'u'
            for key,dst in _switch_cases(kind, text, args[2:]):
                out(f'if({self.value(args[0])}=={key}{suffix})')
                self.edge(b,dst)
            self.edge(b,args[1])
            return
        if op=='cmpxchg':
            self.atomic(i,args[0],args[2],self.value(args[1]))
            return
        if op=='extractvalue' and _type(args[0]) in ('{ i32, i1 }','{ i64, i1 }'):
            index=0 if _type(i) in ('i32','i64') else 1
            out(f'{self.env[i]}={self.value(args[0])}[{index}];')
            return
        if op=='atomicrmw':
            self.atomic(i,*args)
            return
        if op=='inttoptr':
            require(i in self.casts and _type(i)=='ptr')
            out(f'{self.env[i]}=0L;')
            return
        if op in ('load','store'):
            require(not re.search(r'\b(atomic|volatile)\b',text))
            if op=='store' and _type(args[0])=='ptr':
                from .tables import store_offset
                return store_offset(self,*args)
            if self.segments:
                from . import tables
                if i in self.table_loads:
                    return tables.lookup(self,i,args[-1])
                if self.ptr.get(args[-1]) in self.segments:
                    return tables.access(self,i,args[-1],args[0] if op=='store' else None)
            # Clang coalesces four adjacent byte clears into an
            # unaligned word store. Keep per-byte bounds and ownership.
            if (op=='store' and re.search(r'store i32 0, ptr %\d+, align 1\b',text)
                    and self.ptr.get(args[1]) in self.byte_outputs
                    and 0<=self.ptr[args[1]]<len(self.args)):
                for j in range(4):
                    self.memory(i,args[1],args[0],zero_byte=j)
                return
            if i in self.clamps:
                slot,load=self.clamps[i]
                out(f'#ifndef MP_FRESH_{slot}')
                out(f'if ({self.value(args[0])}!={self.value(load)})')
                out('#endif')
                out('{')
            self.memory(i,args[-1],args[0] if op=='store' else None)
            if i in self.clamps:
                out('}')
            return
        if self.warps and (_type(i)=='i4' or any(_type(a)=='i4' for a in args)):
            from .reduction import nibble
            out(f'{self.env[i]}={nibble(self,i,args)};')
            return
        if _type(i)=='i33':
            if op=='zext':
                expr=f'ulong({self.value(args[0])})'
            else:
                x,y=map(self.value,args)
                if op=='lshr':
                    out(f'if({y}>=33ul)'+'{fail(4u);return;}')
                symbol={'add':'+','sub':'-','mul':'*','lshr':'>>','and':'&','or':'|','xor':'^'}[op]
                expr=f'(({x} {symbol} {y}) & 0x1fffffffful)'
            out(f'{self.env[i]}={expr};')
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
        if self.warps and _type(i) in ('<2 x float>','<2 x i32>','<2 x i16>') and op in ('shufflevector','shl','lshr','ashr','sdiv','srem','udiv','urem'):
            from .tile import pair
            out(f'{self.env[i]}={pair(self,i,args)};')
            return
        dst=self.types[_type(i)]
        if (op=='icmp' and args[0] in self.table_loads and _type(args[0])=='ptr'
                and args[1].value_kind.name=='constant_pointer_null'):
            slot=self.ptr[args[0]]
            tag=f'meta{slot}[entry_{self.env[args[0]]}+2u]'
            out(f'if(!{tag})'+'{fail(1u);return;}')
            test='==' if 'icmp eq ptr ' in text else '!='
            out(f'{self.env[i]}=({tag}{test}6u);')
            return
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
        if self.binary and op=='fpext' and _type(i)=='double':
            expr=f'mp_promote({x},errors)'
        elif self.binary and op in ('fptosi','fptoui') and t=='double' and (op=='fptoui' or _type(i)=='i64'):
            signed='true' if op=='fptosi' else 'false'
            expr=f'{dst}(mp_trunc64({x},{signed},{int(_type(i)[1:])},errors))'
        elif self.binary and op in ('sitofp','uitofp') and _type(i)=='double' and (op=='uitofp' or t=='i64'):
            signed='true' if op=='sitofp' else 'false'
            expr=f'mp_intdouble(ulong({x}),{signed},errors)'
        elif self.binary and op=='fptosi' and t=='double':
            expr=f'mp_trunc32({x},errors)'
        elif self.binary and op=='fptrunc' and t=='double':
            expr=f'mp_narrow({x},errors)'
        elif self.binary and op=='bitcast' and {t,_type(i)}=={'double','i64'}:
            expr=x
        elif self.binary and op=='fdiv' and t=='double':
            expr=f'mp_div64({x},{xs[1]},errors)'
        elif self.binary and op=='fcmp' and t=='double':
            comp=re.search(r'fcmp [ou](eq|ne|lt|gt|le|ge) double',text)
            require(comp)
            expr=f'(mp_order64({x},errors) {_TEST[comp[1]]} mp_order64({xs[1]},errors))'
        elif self.binary and op in ('fmul','fadd','fsub','fneg','sitofp') and _type(i)=='double':
            if op=='sitofp':expr=f'mp_i32double({x})'
            elif op=='fneg':expr=f'({x}^(1ul<<63))'
            else:
                y=xs[1] if op!='fsub' else f'({xs[1]}^(1ul<<63))'
                method='mp_product' if op=='fmul' else 'mp_combine'
                expr=f'mp_pack({method}(mp_unpack({x},errors),mp_unpack({y},errors)),errors)'
        elif op=='getelementptr':
            if self.binary:
                record=re.search(r'getelementptr (?:(?:inbounds|nuw|nusw) )*%(struct\.\w+),',text)
                if record and self.layouts.get(record[1])==('double','double'):
                    require(len(args) in (2,3) and 0<=self.ptr[i]<len(self.args))
                    require(len(args)==2 or (args[2].is_constant and args[2].get_constant_value() in (0,1)))
                    field=0 if len(args)==2 else args[2].get_constant_value()
                    out(f'{self.env[i]}=long(ulong({x})+ulong({_SIGN[_type(args[1])]}({xs[1]}))*16ul+{8*field}ul);')
                    return
            # Typed GEPs can precede raw integer packet copies even
            # without a floating-point load or arithmetic instruction.
            text=re.sub(r'\bdouble\b','i64',text)
            if self.ptr[i] in self.shared and re.search(r'%struct\.(?:float|u?int)4',text):
                from .transfers import vector_gep
                return vector_gep(self,i,args,text)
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
            if self.ptr[i] in self.shared and 3<=len(args)<=5:
                array=re.search(r'((?:\[\d+ x ){2,3})(i8|i16|i32|i64|float)\]+,',text)
                if array:
                    from math import prod
                    dims=list(map(int,re.findall(r'\d+',array[1])))
                    n,elem=self.shared[self.ptr[i]]
                    require(elem==array[2] and 0<prod(dims)<=n and n%prod(dims)==0
                            and len(args)-2<=len(dims) and args[1].is_constant and args[1].get_constant_value()==0)
                    terms=[f'ulong({_SIGN[_type(a)]}({self.value(a)}))*{prod(dims[j+1:])}ul' for j,a in enumerate(args[2:])]
                    out(f'{self.env[i]}=long(ulong({x})+'+'+'.join(terms)+');')
                    return
            if len(args)==3 and self.ptr[i] in self.shared:
                matrix=re.search(r'\[(\d+) x \[(\d+) x (float|i32|i64)\]\],',text)
                if matrix:
                    n,elem=self.shared[self.ptr[i]]
                    require(matrix[3]==elem and int(matrix[1])*int(matrix[2])==n
                            and args[1].is_constant and args[1].get_constant_value()==0)
                    row=f'ulong({_SIGN[_type(args[2])]}({xs[2]}))'
                    out(f'{self.env[i]}=long(ulong({x})+{row}*{matrix[2]}ul);')
                    return
            if len(args)==4 and self.ptr[i] in self.shared:
                n,elem=self.shared[self.ptr[i]]
                matrix=re.search(r'\[(\d+) x \[(\d+) x (float|i32|i64)\]\],',text)
                require(matrix and matrix[3]==elem and int(matrix[1])*int(matrix[2])==n
                        and args[1].is_constant and args[1].get_constant_value()==0,'Invalid matrix stride')
                row,col=[f'ulong({_SIGN[_type(a)]}({self.value(a)}))' for a in args[2:]]
                out(f'{self.env[i]}=long(ulong({x})+{row}*{matrix[2]}ul+{col});')
                return
            if len(args)==3 and (self.ptr[i] in self.shared or self.ptr[i] in self.private):
                n,elem=(self.shared if self.ptr[i] in self.shared else self.private)[self.ptr[i]]
                if self.ptr[i] == self.dynamic_slot:
                    # Extern GEP types still carry the original unsized array.
                    n = 0
                # Clang can fold a constant matrix row into the pointer.
                # The GEP then describes one row of the original allocation.
                row=re.search(r'getelementptr (?:(?:inbounds|nuw|nusw) )*\[(\d+) x (float|i32|i8|i64|half|i16)\],',text)
                require(args[1].is_constant and args[1].get_constant_value()==0 and row and
                        row[2]==elem and (int(row[1])==n or 0<int(row[1])<n and n%int(row[1])==0),
                        'Invalid shared offset')
                out(f'{self.env[i]}=long(ulong({x})+ulong({_SIGN[_type(args[2])]}({xs[2]})));')
                return
            vector=re.search(r'getelementptr (?:(?:inbounds|nuw|nusw) )*%struct\.(float|uint|int|uchar|char|ushort|short)([234]),',text)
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
                elem={'float':'float','uchar':'i8','char':'i8',
                      'short':'i16','ushort':'i16'}.get(vector[1],'i32')
                require(self.layouts.get('struct.'+vector[1]+vector[2])==(elem,)*width,
                        'Invalid vector layout')
                if elem=='i8' and width==4:
                    self.byte_packets.add(self.ptr[i])
                unit={'i8':1,'i16':2}.get(elem,4)
                require(len(args) in (2,3) and _type(args[1]) in _SIGN)
                field=0
                if len(args)==3:
                    require(args[2].is_constant and _type(args[2])=='i32')
                    field=args[2].get_constant_value()
                    require(field<width)
                idx=f'ulong({_SIGN[_type(args[1])]}({xs[1]}))'
                out(f'{self.env[i]}=long(ulong({x})+{idx}*{unit*width}ul+{field*unit}ul);')
                return
            if self.ptr[i] in self.records and 0<=self.ptr[i]<len(self.args) and not self.warps:
                record=re.search(r'getelementptr (?:(?:inbounds|nuw|nusw) )*(?:\[\d+ x )?%"?(struct\.[\w.:]+)"?\]?,',text)
                field=re.search(r'getelementptr (?:(?:inbounds|nuw|nusw) )*\[\d+ x (i32|float)\],',text)
                if record or field:
                    require(len(args)==2 and record and '[' not in record[0] or len(args)==3
                            and '[' in (record or field)[0] and args[1].is_constant
                            and args[1].get_constant_value()==0,'Expected a record stride')
                    stride=self.record_sizes.get(record[1]) if record else 4
                    require(stride and 0<stride<=65536 and _type(args[-1]) in _SIGN)
                    index=f'ulong({_SIGN[_type(args[-1])]}({xs[-1]}))'
                    out(f'{self.env[i]}=long(ulong({x})+{index}*{stride}ul);')
                    return
            if (self.ptr[i] in self.tables or self.ptr[i] in self.pointer_outputs) and re.search(r'getelementptr (?:(?:inbounds|nuw|nusw) )*ptr,',text):
                require(len(args)==2 and i not in self.entries and _type(args[1]) in _SIGN)
                out(f'{self.env[i]}=long(ulong({x})+ulong({_SIGN[_type(args[1])]}({xs[1]}))*8ul);')
                return
            gep=re.search(r'getelementptr (?:(?:inbounds|nuw|nusw) )*(float|i32|i64|i8|i16|half|bfloat),',text)
            require(len(args)==2 and gep,'Expected a scalar pointer stride')
            offset=f'{_SIGN[_type(args[1])]}({xs[1]})'
            size=8 if gep[1]=='i64' else 1 if gep[1]=='i8' else 2 if gep[1] in _SMALL else 4
            if self.ptr[i] in self.shared or self.ptr[i] in self.private:
                elem=(self.private if self.ptr[i] in self.private else self.shared)[self.ptr[i]][1]
                stride={'i8':1,'i64':8,'half':2,'i16':2}.get(elem,4)
                if size==1 and stride!=1 and args[1].is_constant:
                    width=int(_type(args[1])[1:])
                    delta=args[1].get_constant_value()
                    if delta>=1<<(width-1):
                        delta-=1<<width
                    require(delta%stride==0,'Unaligned local pointer')
                    offset=f'{delta//stride}l'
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
        elif i in self.contractions:
            side, terms = self.contractions[i]
            left, right = map(self.value, terms)
            addend = xs[1-side]
            if op == "fsub":
                if side:
                    left = f"-({left})"
                else:
                    addend = f"-({addend})"
            expr = f"fma({left},{right},{addend})"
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
            require({t,_type(i)} in ({'float','i32'},{'<2 x i16>','i32'},{'half','i16'},{'bfloat','i16'},{'float','<1 x i32>'},{'<2 x i32>','<2 x float>'}))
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
            from .provenance import selected_cast
            predicate=selected_cast(self,i)
            operand=f'(({predicate}) ? ({x}) : 0.f)' if predicate else x
            out(f'if(!(trunc({operand})>={lo} && trunc({operand})<{hi}))'+'{fail(4u);return;}')
            expr=f'{dst}({cast}({operand}))'
        elif op in ('sitofp','uitofp') and _type(i)=='double':
            # Integers in this interval split exactly into two FP32 words.
            signed=op=='sitofp'
            value=f'long({_SIGN[t]}({x}))' if signed else f'ulong({x})'
            if t=='i64':
                cond=f'{value} < -4294967296l || {value} > 4294967296l' if signed else f'{value}>4294967296ul'
                out(f'if({cond})'+'{fail(128u);return;}')
            high=f'float({value})'
            expr=f'float2({high},float(long({value})-long({high})))'
        elif self.warps and op in ('sitofp','uitofp') and t=='<2 x i1>':
            require(_type(i)=='<2 x float>')
            yes='-1.f' if op=='sitofp' else '1.f'
            expr=f'select(float2(0.f),float2({yes}),{x})'
        elif op in ('sitofp','uitofp'):
            expr=f'float({_SIGN[t]}({x}))' if op=='sitofp' else f'float({x})'
        elif op in ('icmp','fcmp'):
            cond=re.search(r'\b[if]cmp (?:(?:samesign|contract) )?(\w+) ',text)[1]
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
            if i in self.load_choices or i in self.store_choices:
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
        if self.wide and _type(i)=='double' and (not self.ordered or op in ('fmul','fadd')):
            val=self.env[i]
            out(f'if(!all(isfinite({val})) || ({val}.x!=0.f && abs({val}.x)<0x1p-100f) || abs({val}.x)>0x1p100f)'+'{fail(128u);return;}')
            if op in ('fmul','fdiv'):
                out(f'if({val}.x==0.f && ({x}).x!=0.f && ({xs[1]}).x!=0.f)'+'{fail(128u);return;}')

    def barrier(self):
        self.code.append(f'next={self.continuation}u; break; }} case {self.continuation}: '+'{')
        self.continuation+=1

    def generate(self):
        from .shared import synchronized_loops,broadcast_joins
        broadcasts=broadcast_joins(self.blocks,self.ptr,self.shared) if self.shared and not self.warps else set()
        latches,joins=synchronized_loops(self.blocks,self.ptr,self.shared) if self.shared and not self.warps else (set(),set())
        for b in self.blocks:
            self.code.append(f'case {self.labels[b]}: '+'{')
            # Reconverge at the entry to a full-warp shuffle or vote block.
            # Wait before any side effects. A missing participant still
            # fails at the bounded interpreter budget or the mask check.
            for inst in b.instructions:
                if inst.opcode=='call':
                    operands=list(inst.operands)
                    if operands[-1].name.startswith('llvm.nvvm.barrier'):
                        break
                    if ((operands[-1].name.startswith('mp_shuffle_') or
                         operands[-1].name in ('__ballot_sync','__any_sync','__all_sync')) and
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
                if (after_barrier or i in broadcasts) and i.opcode=='load':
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
        bindings+=len(self.textures)+len(self.segments)+bool(self.dimensions)+int(sum(self.storage)>3583)
        self.packed_sizes=bindings>30
        # A second level of compaction for kernels with many pointers.
        # Use the high word of each packed length for an element offset.
        self.grouped=self.packed_sizes and bindings-len(self.access)>30
        arenas={}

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
                if self.grouped and spec[0]=='read':
                    arenas[spec[1]]=word
                    self.declarations.append(f'device const {word} *b{j}=arena_{spec[1]}+(mp_params[{j}]>>32);')
                else:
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
                    word={'i1':'int','i8':'int','i16':'int','i32':'int','float':'float','i64':'long','double':'long'}[_type(a)]
                    raw=f'mp_params[{j}]'
                    if word!='long':
                        raw=f'uint({raw})'
                    self.declarations.append(f'{word} a{j}=as_type<{word}>({raw});')
                else:
                    self.signature.append(('constant '+{'i1':'int','i8':'int','i16':'int','i32':'int','float':'float','i64':'long','double':'long'}[_type(a)]+' &')+f'a{j}')
        for kind,word in sorted(arenas.items()):
            self.signature.append(f'device const {word} *arena_{kind}')
        if pack:
            self.signature.append('constant ulong *mp_params')
        if self.dimensions:
            self.signature.append("constant int *mp_layout")
        for slot in sorted(self.segments):
            self.signature.append(f'device const uint *meta{slot}')
        for j in sorted(self.textures):
            self.signature.append(f'constant int *tex{j}')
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
        if self.ordered_grid:
            require(not self.shared and self.continuation==len(self.blocks)
                    and len(self.signature)<=34 and not self.textures)
            # A deeply nested loop intermittently stopped early on M5 with
            # large lane functions. Flatten the bounded grid and reconstruct
            # x-first coordinates, with lanes advancing before blocks.
            params=self.signature[:-4]
            names=[re.search(r'(\w+)$',p)[1] for p in params]
            helper='inline void mp_ordered('+', '.join(params+['uint3 lane','uint3 group_id','uint3 size','uint3 groups','thread uint &budget'])+'){'
            body[0]=body[0].replace('switch(pc){','if(!budget){fail(8u);return;} --budget; switch(pc){')
            body=[re.sub(r'uint owner=1u\+lane\.x[^;]*;', 'uint owner=1u;',s) for s in body]
            self.signature=params[:-1]+['constant uint *config',params[-1]]
            self.ordered_source=[helper,*self.declarations,*body]
            self.declarations=[]
            body=['uint budget=4194304u;',
                  'uint3 size=uint3(config[0],config[1],config[2]),groups=uint3(config[3],config[4],config[5]);',
                  'uint count=size.x*size.y*size.z*groups.x*groups.y*groups.z;',
                  'for(uint index=0;index<count;index++){',
                  'uint t=index;uint a=t%size.x;t/=size.x;uint b=t%size.y;t/=size.y;uint c=t%size.z;t/=size.z;',
                  'uint x=t%groups.x;t/=groups.x;uint y=t%groups.y;uint z=t/groups.y;',
                  'mp_ordered('+','.join(names)+',uint3(a,b,c),uint3(x,y,z),size,groups,budget);',
                  'if(atomic_load_explicit(errors,memory_order_relaxed))return;',
                  f'}}atomic_fetch_or_explicit(errors,{ORDERED_COMPLETE}u,memory_order_relaxed);}}']
        from .tile import matrix_source,scratch_source
        from . import wide,textures,binary64,elementary,directed,exponential
        return tuple(abi),'\n'.join(['#include <metal_stdlib>','using namespace metal;',
           '#pragma METAL fp math_mode(safe)','#pragma METAL fp contract(off)',
           '#define fail(e) atomic_fetch_or_explicit(errors,e,memory_order_relaxed)',
           'inline float mp_flush(float x){return abs(x)<0x1p-126f ? copysign(0.f,x) : x;}',
           _CLAIM if self.outline_checks else '',scratch_source(self),
           directed.SOURCE if self.directed else '',
           exponential.SOURCE if self.ex2_ftz else '',
           binary64.SOURCE if self.binary else '',elementary.SOURCE if self.elementary else '',
           textures.MSL if self.textures else '',
           *self.table_source,wide.SOURCE if self.wide else '',
           matrix_source(self.matrix_kind) if hasattr(self,'matrix_kind') else '',
           *getattr(self,'ordered_source',[]),
           'kernel void mp_run('+', '.join(self.signature)+'){',*self.declarations,
           *([f'if(lane.x>={self.live_lanes}u) return;'] if self.live_lanes else []),*body])


_CLAIM = '''
__attribute__((noinline)) bool mp_claim(device atomic_uint* claims,
        device atomic_uint* errors, ulong offset, ulong width, int count, uint owner) {
    ulong pos = offset / width;
    if (offset % width || pos >= ulong(count)) { fail(1u); return false; }
    uint prior = atomic_fetch_max_explicit(claims + pos, owner, memory_order_relaxed);
    if (prior && prior != owner) { fail(2u); return false; }
    return true;
}
'''


def _scalar_bounds(args):
    # LLVM signext/zeroext distinguishes signed and unsigned small integers
    # at the call boundary. Do not infer signedness from use inside a kernel.
    for index,arg in enumerate(args):
        kind=_type(arg)
        if kind not in ('i8','i16'):
            continue
        attrs=set(arg.attributes)
        bits=int(kind[1:])
        if (b'signext' in attrs) != (b'zeroext' in attrs):
            high=1 << (bits-1) if b'signext' in attrs else 1 << bits
            yield index,(-high if b'signext' in attrs else 0,high-1)


def lower(fn,warps,capacity=0,*,lifted=False,dynamic_words=0,tile32=()):
    require('ptx_kernel void ' in str(fn).split('{',1)[0] and not fn.is_declaration,
            'Expected a CUDA kernel definition')
    gen=_Emitter(fn,warps,capacity,lifted,dynamic_words)
    require(type(tile32) is tuple and all(warps and type(j) is int and
            0<=j<len(gen.args) and gen.args[j].type.is_pointer for j in tile32))
    gen.tile32=frozenset(tile32)
    abi,msl=gen.generate()
    sizes=gen.storage
    unit=1 if (0,'i8') in gen.shared.values() else 4
    limit=(3583-sum(sizes))*unit if 0 in sizes else None
    max_threads=1024
    if not warps:
        for attr in fn.attributes:
            match=re.search(rb'"nvvm\.maxntid"="([^"]+)"',attr)
            if match:
                require(match[1].isdigit() and 0<int(match[1])<=1024,'Invalid launch bound')
                max_threads=int(match[1])
    return Kernel(fn.name,abi,msl,len(gen.blocks),len(gen.ops),warps,limit,gen.scratch_words,max_threads,tuple(sorted(gen.dimensions.items())),gen.packed_sizes,
                  dynamic_ir=(str(fn.module) if limit and not warps and not lifted and not capacity
                              and list(gen.shared.values()) in ([(0,'float')],[(0,'i32')]) else None),
                  grouped_inputs=gen.grouped,shared_unit=unit,
                  pointer_outputs=tuple(sorted(gen.pointer_outputs.items())),
                  textures=tuple(sorted(gen.textures.items())),
                  snapshot_slots=tuple(sorted(gen.snapshot_slots)),
                  scalar_bounds=tuple(_scalar_bounds(gen.args)),
                  ordered_grid=gen.ordered_grid,byte_packets=tuple(sorted(gen.byte_packets)),
                  narrow_cas=tuple(j for j,k in gen.reductions.items() if k=="insert"),
                  tables=tuple(sorted(gen.tables)),segments=tuple(sorted(gen.segments)),
                  packed_float_inputs=tuple(sorted(j for j in gen.float_pairs if abi[j]==('read','i64'))))
