"""Compile a bounded CUDA C kernel to an immutable numeric plan. No source passthrough."""
from dataclasses import dataclass
from functools import lru_cache
from itertools import permutations
from .cuda_helpers import definitions,split
import re


_MATH={'tanhf':'precise::tanh','expf':'precise::exp','logf':'precise::log',
       'fabsf':'abs','sqrtf':'precise::sqrt','sinf':'precise::sin','cosf':'precise::cos',
       'rsqrtf':'precise::rsqrt','fmaf':'fma','fminf':'fmin','fmaxf':'fmax'}
_ARITY={'fmaf':3,'fminf':2,'fmaxf':2}


@dataclass(frozen=True)
class Program:
    args: tuple
    output: int
    bound: bool
    tile: int
    stage: tuple
    store: tuple
    fill: tuple = ()
    locals: tuple = ()
    layouts: tuple = ()
    reduction: str = ''
    grid_stride: bool = False
    dynamic_shared: bool = False
    extra_tiles: tuple = ()
    updates: tuple = ()
    extra_stores: tuple = ()


def _require(condition):
    if not condition:
        raise ValueError("Outside the CUDA subset")


@lru_cache(maxsize=64)
def lower(source, name, *, output_slot=None):
    try:
        from pycparser import c_ast as ast, c_parser
    except ImportError:
        return None
    if not isinstance(name,str) or not isinstance(source,str) or len(source)>8192:
        return None
    try:
        units,source=split(source)
    except ValueError:
        return None
    match=re.fullmatch(r'\s*extern\s+"C"\s+__global__\s+(void\s+([A-Za-z_]\w*)\s*\(.*\})\s*',
                       source,re.ASCII|re.DOTALL)
    if not match or match[2]!=name or re.search(r'[^\w\s.{}\[\](),;=+*/%<>?:&|-]|\bstatic\b|/[*\/]',match[1],re.ASCII):
        return None
    try:
        body=re.sub(r'\b__shared__\b','static',match[1])
        # Map CUDA's spelling only in pointer declarations. Output storage
        # is already checked against each read buffer at launch.
        if re.search(r'\brestrict\b',body):
            return None
        body=re.sub(r'\b__restrict__\b','restrict',body)
        tree=c_parser.CParser().parse(body)
        return _lower(ast,tree,name,output_slot,units)
    except (c_parser.ParseError,ValueError,TypeError,IndexError,AttributeError,RecursionError):
        return None


def _terms(layout):
    # Each coordinate has the product of the faster-moving extents as its stride.
    return sorted(''.join(sorted(axis+layout[i+1:].upper())) for i,axis in enumerate(layout))


_VOLUME_LAYOUTS={tuple(_terms(order)):order for n in range(1,4)
                 for order in map(''.join,permutations('xyz',n))}


def _volume_layout(node, addresses, dimensions):
    """Recognize packed mixed-radix addresses, including expanded stride products.

    Only sums and products of known coordinates and positive extents may occur.
    No cancellation, repeated terms or free constants can hide an invalid access.
    """
    def expand(expr):
        if isinstance(expr,str):
            if expr in dimensions:
                return [dimensions[expr]]
            _require(expr in addresses)
            return _terms(addresses[expr])
        _require(isinstance(expr,tuple) and expr[0] in ('+','*'))
        op,left,right=expr
        a,b=expand(left),expand(right)
        terms=a+b if op=='+' else [''.join(sorted(x+y)) for x in a for y in b]
        _require(len(terms)<=3 and all(len(t)<=3 for t in terms))
        return terms

    result=_VOLUME_LAYOUTS.get(tuple(sorted(expand(node))))
    _require(result is not None)
    return result


def _lower(a,tree,name,output_slot,units):
    lane_alias=None

    def simple(t,kind):
        return isinstance(t,a.TypeDecl) and isinstance(t.type,a.IdentifierType) and t.type.names==[kind]

    def ident(node):
        _require(isinstance(node,a.ID))
        return node.name

    def index(node,axis='x'):
        if isinstance(node,a.StructRef):
            _require(node.type=='.' and ident(node.field)==axis and ident(node.name) in builtins)
            return ident(node.name)
        if isinstance(node,a.BinaryOp) and node.op in ('+','*','-','%'):
            return (node.op,index(node.left,axis),index(node.right,axis))
        if isinstance(node,a.Constant) and node.type=='int' and node.value=='1':
            return 1
        key=ident(node)
        _require(key not in builtins)
        return 'threadIdx' if key==lane_alias else key

    def declaration(node):
        _require(isinstance(node,a.Decl) and not node.init and not node.bitsize and not node.storage
                 and not node.funcspec and not node.align and node.name)
        return node.name

    builtins={'threadIdx','blockIdx','blockDim'}
    _require(name not in _MATH)
    used=builtins|set(_MATH)|{name,'__syncthreads','gridDim','warpSize'}
    helpers={}
    if units:
        from pycparser import c_parser
        helpers=definitions(a,c_parser.CParser(),units,used,_MATH)
        used.update(helpers)
    _require(len(tree.ext)==1 and isinstance(tree.ext[0],a.FuncDef))
    fn=tree.ext[0]
    _require(declaration(fn.decl)==name and name not in builtins and not fn.param_decls
             and simple(fn.decl.type.type,'void'))
    params=fn.decl.type.args.params
    _require(2<=len(params)<=10)
    kinds=[]
    slots={}
    for i,p in enumerate(params):
        key=declaration(p)
        _require(key not in used)
        used.add(key)
        slots[key]=i
        if isinstance(p.type,a.PtrDecl):
            _require(p.type.quals in ([],['restrict']) and simple(p.type.type,'float') and p.quals in ([],['const']))
            # An explicit host ABI can prove a plain float pointer is only
            # read. The store checker still requires the designated target.
            kinds.append('read' if p.quals or output_slot is not None and i!=output_slot else 'write')
        elif simple(p.type,'float') and p.quals in ([],['const']):
            kinds.append('scalar')
        else:
            _require(simple(p.type,'int') and p.quals in ([],['const']))
            kinds.append('size')
    outputs=tuple(i for i,k in enumerate(kinds) if k=='write')
    _require(1<=len(outputs)<=4 and 'read' in kinds)
    int_count=kinds.count('size')
    _require(int_count<=1 or (int_count<=6 and kinds[-int_count:]==['size']*int_count))
    lines=list(fn.body.block_items)
    # A fourth integer on a plane can be a leading dimension. The guard
    # and complete address proof below must account for every extra scalar.
    pitched=int_count>2 and len(lines)>=3 and isinstance(lines[2],a.If)
    rank=2 if pitched else int_count
    _require(rank<=3)
    plane=rank>=2
    volume=rank==3
    dimensions={}
    layouts=[None]*len(params) if plane else []
    addresses={}
    output=kinds.index('write')
    bounded=int_count>0
    tile=0
    shared=None
    tiles={}
    extra_tiles=()
    updates=[]
    published=set()
    reads=set()
    updating=False
    stage=()
    dynamic=False
    if len(outputs)>1:
        _require(rank==1 and not (isinstance(lines[0],a.Decl) and lines[0].storage))
    if isinstance(lines[0],a.Decl) and lines[0].storage in (['static'],['extern','static']):
        _require(not volume and not pitched)
        buf=lines.pop(0)
        dynamic=buf.storage==['extern','static']
        shared=buf.name
        _require(shared and shared not in used and not buf.init and not buf.quals
                 and not buf.funcspec and not buf.align and isinstance(buf.type,a.ArrayDecl)
                 and not buf.type.dim_quals)
        if dynamic:
            _require(not plane and buf.type.dim is None)
        else:
            _require(buf.type.dim.type=='int' and re.fullmatch('[1-9][0-9]{0,3}',buf.type.dim.value))
            tile=int(buf.type.dim.value)
            _require(tile<=1024)
        row=buf.type.type
        if plane:
            _require(tile<=32 and isinstance(row,a.ArrayDecl) and not row.dim_quals)
            width=row.dim
            if isinstance(width,a.BinaryOp):
                _require(width.op=='+' and index(width.right)==1 and width.left.value==str(tile))
                width=width.left
            _require(isinstance(width,a.Constant) and width.type=='int'
                     and width.value in (str(tile),str(tile+1)))
            row=row.type
        _require(simple(row,'float'))
        used.add(shared)
        tiles[shared]=0
        # Only static arrays with matching extents share this
        # block. Initial loads cannot see any threadgroup data.
        while lines and isinstance(lines[0],a.Decl) and lines[0].storage==['static']:
            other=lines.pop(0)
            _require(not dynamic and not plane and len(tiles)<4
                     and other.name and other.name not in used and not other.init
                     and not other.quals and not other.funcspec and not other.align
                     and isinstance(other.type,a.ArrayDecl) and not other.type.dim_quals
                     and simple(other.type.type,'float') and isinstance(other.type.dim,a.Constant)
                     and other.type.dim.type=='int' and other.type.dim.value==str(tile))
            tiles[other.name]=len(tiles)
            used.add(other.name)
    def integer(decl):
        _require(isinstance(decl,a.Decl) and decl.name and decl.name not in used
                 and simple(decl.type,'int') and decl.quals in ([],['const']) and not decl.storage
                 and not decl.funcspec and not decl.align)
        used.add(decl.name)
        return decl.name

    if shared and not plane and isinstance(lines[0],a.Decl) and isinstance(lines[0].init,a.StructRef):
        alias=lines.pop(0)
        _require(index(alias.init)=='threadIdx')
        lane_alias=integer(alias)
    # A canonical grid-stride loop partitions [0,n) into residue classes.
    # Only element-local bodies are legal, so Metal can assign one lane per
    # logical element even when the CUDA launch has fewer physical lanes.
    loop=None
    def stride_product(expr):
        if not isinstance(expr,a.BinaryOp) or expr.op!='*':
            return False
        factors=(expr.left,expr.right)
        return (all(isinstance(p,a.StructRef) and p.type=='.' and ident(p.field)=='x'
                    for p in factors) and {ident(p.name) for p in factors}=={'gridDim','blockDim'})

    stride_name=None
    if not shared and not plane and bounded and isinstance(lines[-1],(a.For,a.While)):
        loop=lines.pop()
        if isinstance(loop,a.For) and loop.init is not None:
            _require(isinstance(loop.init,a.DeclList) and len(loop.init.decls)==1)
            lines.extend(loop.init.decls)
        # Reserve the stride name without admitting it into the expression
        # environment. No other reads or writes of this local can then bind.
        if len(lines)==2:
            for i,stmt in enumerate(lines):
                if isinstance(stmt,a.Decl) and stride_product(stmt.init):
                    stride_name=integer(lines.pop(i))
                    break
        _require(len(lines)==1)
    axes={}
    immutable=set()
    for _ in range(max(1,rank)):
        decl=lines.pop(0)
        key=integer(decl)
        if decl.quals:
            immutable.add(key)
        _require(isinstance(decl.init,a.BinaryOp) and decl.init.op=='+')
        left,right=decl.init.left,decl.init.right
        last=left if isinstance(right,a.BinaryOp) else right
        axis='x' if isinstance(last,a.ID) and last.name==lane_alias else ident(last.field)
        _require(axis in tuple('xyz'[:max(1,rank)]) and axis not in axes)
        products=(('*','blockIdx','blockDim'),('*','blockDim','blockIdx'))
        terms=(index(left,axis),index(right,axis))
        _require((terms[0]=='threadIdx' and terms[1] in products) or
                 (terms[1]=='threadIdx' and terms[0] in products))
        axes[axis]=key
    pos=axes['x']
    local_ids={}

    def layout_for(sub):
        if volume:
            return _volume_layout(sub,addresses,dimensions)
        return addresses.get(sub)

    arguments=None
    budget=4096

    def expression(node,depth=0):
        nonlocal arguments,budget
        budget-=1
        _require(depth<=16 and budget>=0)
        if isinstance(node,a.FuncCall):
            key=ident(node.name)
            _require(isinstance(node.args,a.ExprList))
            values=tuple(expression(child,depth+1) for child in node.args.exprs)
            if key in helpers:
                params,expr=helpers[key]
                _require(len(values)==len(params))
                previous=arguments
                arguments=dict(zip(params,values))
                try:
                    return expression(expr,depth+1)
                finally:
                    arguments=previous
            _require(key in _MATH and len(values)==_ARITY.get(key,1))
            return 'math',key,*values
        if isinstance(node,a.TernaryOp):
            test=node.cond
            _require(isinstance(test,a.BinaryOp) and test.op in ('<','>','<=','>='))
            return ('select',test.op,expression(test.left,depth+1),expression(test.right,depth+1),
                    expression(node.iftrue,depth+1),expression(node.iffalse,depth+1))
        if isinstance(node,a.BinaryOp):
            if node.op=='/':
                _require(isinstance(node.left,a.Constant) and isinstance(node.right,a.Constant))
                left,right=expression(node.left,depth+1),expression(node.right,depth+1)
                _require(right[1]>0 and 1.18e-38<=left[1]/right[1]<=3.4e38)
                return '/',left,right
            _require(node.op in ('+','-','*'))
            return node.op,expression(node.left,depth+1),expression(node.right,depth+1)
        if isinstance(node,a.UnaryOp):
            _require(node.op=='-')
            return 'neg',expression(node.expr,depth+1)
        if isinstance(node,a.Constant):
            _require(node.type=='float' and re.fullmatch(r'(?:[0-9]+\.[0-9]*|\.[0-9]+)[fF]',node.value))
            v=float(node.value[:-1])
            _require(v==0 or 1.18e-38<=v<=3.4e38)
            return 'literal',v
        if isinstance(node,a.ID):
            if arguments is not None:
                _require(node.name in arguments)
                # Charge for the full substituted subtree to bound repeated
                # nested helper expansion, including duplicate arguments.
                value=arguments[node.name]
                budget-=len(repr(value))//8
                _require(budget>=0)
                return value
            if node.name in local_ids:
                return 'local',local_ids[node.name]
            _require(node.name in slots and kinds[slots[node.name]]=='scalar')
            return 'scalar',slots[node.name]
        _require(isinstance(node,a.ArrayRef))
        key=ident(node.name)
        sub=index(node.subscript)
        if key in tiles:
            _require(key in published)
            reads.add(key)
            for label,pattern in [('same','threadIdx'),('reverse',('-',('-','blockDim',1),'threadIdx')),
                                  ('next',('%',('+','threadIdx',1),'blockDim'))]:
                if sub==pattern:
                    return ('tile',label,tiles[key]) if tiles[key] else ('tile',label)
            raise ValueError("Unproven shared index")
        _require(not updating and key in slots and kinds[slots[key]]=='read')
        if plane:
            access=layout_for(sub)
            slot=slots[key]
            _require(access is not None and layouts[slot] in (None,access))
            layouts[slot]=access
            return 'read',slot,access
        _require(sub==pos)
        return 'read',slots[key]

    for helper_args,expr in helpers.values():
        arguments={key:('literal',1.) for key in helper_args}
        expression(expr)
    arguments=None

    def assign(stmt,key,subscript):
        _require(isinstance(stmt,a.Assignment) and stmt.op=='=' and isinstance(stmt.lvalue,a.ArrayRef)
                 and ident(stmt.lvalue.name)==key and index(stmt.lvalue.subscript)==subscript)
        return stmt.rvalue

    def guard(node,op):
        _require(isinstance(node,a.BinaryOp) and node.op==op
                 and ident(node.left)==pos and int_count==1 and ident(node.right)==params[kinds.index('size')].name)

    fill=()
    if shared and not plane:
        def consume_barrier():
            barrier=lines.pop(0)
            _require(isinstance(barrier,a.FuncCall) and ident(barrier.name)=='__syncthreads'
                     and not barrier.args)

        def tile_write():
            return (isinstance(lines[0],a.Assignment) and isinstance(lines[0].lvalue,a.ArrayRef)
                    and ident(lines[0].lvalue.name) in tiles)

        loaded={}
        while tile_write():
            stmt=lines.pop(0)
            key=ident(stmt.lvalue.name)
            _require(key not in loaded)
            value=assign(stmt,key,'threadIdx')
            padding=()
            if bounded:
                # No lane can skip initialization or load past the input.
                _require(isinstance(value,a.TernaryOp))
                guard(value.cond,'<')
                padding=expression(value.iffalse)
                leaf=padding[1] if padding[0]=='neg' else padding
                _require(leaf[0] in ('literal','scalar'))
                value=value.iftrue
            loaded[key]=(expression(value),padding)
        _require(loaded)
        consume_barrier()
        published.update(loaded)
        stage,fill=loaded.get(shared,((),()))
        extra_tiles=tuple(loaded.get(k,((),())) for k in tiles if k!=shared)

        # Intermediate phases run even in tail lanes. They may read only
        # previously published tiles and scalars, never global pointers.
        # A tile cannot be a source and destination in the same phase.
        updating=True
        while tile_write():
            _require(not dynamic and len(updates)<7)
            writes={}
            reads.clear()
            while tile_write():
                stmt=lines.pop(0)
                key=ident(stmt.lvalue.name)
                _require(key not in writes)
                writes[key]=expression(assign(stmt,key,'threadIdx'))
            _require(reads and reads.isdisjoint(writes))
            consume_barrier()
            published.update(writes)
            updates.append(tuple((tiles[k],v) for k,v in writes.items()))
        updating=False
        _require(len(published)==len(tiles))
        if isinstance(lines[0],a.For):
            _require(not updates and not extra_tiles and len(lines)==2 and (dynamic or (tile>=2 and tile & (tile-1)==0)))
            op=_reduction(a,lines,tile,shared,params[output].name,index,ident,integer,used)
            return Program(tuple(kinds),output,bounded,tile,stage,(),fill,reduction=op,dynamic_shared=dynamic)
    if loop is not None:
        _require(pos not in immutable and not lines)
        guard(loop.cond,'<')
        lines=list(loop.stmt.block_items) if isinstance(loop.stmt,a.Compound) else [loop.stmt]
        inc=loop.next if isinstance(loop,a.For) else lines.pop()
        _require(isinstance(inc,a.Assignment) and ident(inc.lvalue)==pos)
        step=inc.rvalue
        if inc.op=='=':
            _require(isinstance(step,a.BinaryOp) and step.op=='+')
            if isinstance(step.left,a.ID) and ident(step.left)==pos:
                step=step.right
            else:
                _require(ident(step.right)==pos)
                step=step.left
        else:
            _require(inc.op=='+=')
        _require(stride_product(step) if stride_name is None else ident(step)==stride_name)
        _require(lines)
    elif bounded:
        check=lines.pop(0)
        _require(isinstance(check,a.If) and check.iffalse is None)
        branch=check.iftrue
        body=branch.block_items if isinstance(branch,a.Compound) else [branch]
        if plane:
            # Derive each extent from its own guard, never from the argument name.
            cond=check.cond
            _require(isinstance(cond,a.BinaryOp) and cond.op in ('&&','||'))
            early=cond.op=='||'
            extents={}
            def tests(node):
                if isinstance(node,a.BinaryOp) and node.op==cond.op:
                    return tests(node.left)+tests(node.right)
                return [node]
            checks=tests(cond)
            _require(len(checks)==rank)
            for test in checks:
                _require(isinstance(test,a.BinaryOp) and test.op==('>=' if early else '<'))
                var,limit=ident(test.left),ident(test.right)
                _require(var in axes.values() and var not in extents and limit in slots
                         and kinds[slots[limit]]=='size')
                extents[var]=limit
                axis=next(k for k,v in axes.items() if v==var)
                kinds[slots[limit]]={'x':'width','y':'height','z':'depth'}[axis]
                dimensions[limit]=axis.upper()
                addresses[var]=axis
            x,y=pos,axes['y']
            if not volume:
                pitches={}
                for param,slot in slots.items():
                    if kinds[slot]=='size':
                        _require(pitched)
                        kinds[slot]='pitch'
                        pitches[param]=slot
                for major,minor,layout in ((y,x,'i'),(x,y,'j')):
                    # A pitched address has a proven slow and fast axis.
                    # The launcher checks its leading dimension in elements.
                    strides={extents[minor]:layout}
                    strides.update({key:(layout,slot) for key,slot in pitches.items()})
                    for stride,label in strides.items():
                        for a1,a2 in ((major,stride),(stride,major)):
                            term=('*',a1,a2)
                            addresses[('+',term,minor)]=label
                            addresses[('+',minor,term)]=label
            if tile:
                _require(not early and len(body)==1)
                value=_transpose(a,body[0],lines,shared,params[output].name,axes,extents,
                                 immutable,integer,ident,index)
                # Each guarded consumer has exactly one live producer in the same square
                # block. Emit the store from that producer, eliminating the shared copy.
                store=expression(value)
                _require(all(layouts[i] for i,k in enumerate(kinds) if k=='read'))
                layouts[output]='j'
                return Program(tuple(kinds),output,True,tile,(),store,layouts=tuple(layouts))
        else:
            early=check.cond.op=='>='
            guard(check.cond,'>=' if early else '<')
        if early:
            _require(len(body)==1 and isinstance(body[0],a.Return) and body[0].expr is None)
        else:
            _require(not lines)
            lines=body
    def branch_value(stmt,leaf,depth=0):
        # Every path must end in exactly one write to the same destination.
        # Lower to the existing select grammar so predicates, both expressions
        # and all reads receive the normal address and operation checks.
        if isinstance(stmt,a.Compound):
            _require(len(stmt.block_items)==1)
            stmt=stmt.block_items[0]
        if isinstance(stmt,a.If):
            _require(depth<4 and stmt.iffalse is not None)
            return a.TernaryOp(stmt.cond,branch_value(stmt.iftrue,leaf,depth+1),
                              branch_value(stmt.iffalse,leaf,depth+1))
        _require(isinstance(stmt,a.Assignment) and stmt.op=='=')
        return leaf(stmt)

    def local_value(stmt,key):
        _require(ident(stmt.lvalue)==key)
        return stmt.rvalue

    _require(1<=len(lines)<=17)
    # In a single-element kernel, "if (p) { store; return; } tail" is
    # equivalent to a complete branch. A grid-stride return would also skip
    # later elements assigned to this thread, so it cannot be folded here.
    if loop is None and not shared and len(outputs)==1:
        while len(lines)>1 and isinstance(lines[-2],a.If) and lines[-2].iffalse is None:
            test=lines[-2]
            arm=test.iftrue.block_items if isinstance(test.iftrue,a.Compound) else None
            if not (arm and len(arm)==2 and isinstance(arm[0],a.Assignment)
                    and isinstance(arm[1],a.Return) and arm[1].expr is None):
                break
            lines[-2:]=[a.If(test.cond,arm[0],lines[-1])]

    mutable=set()
    def update_arm(stmt):
        if isinstance(stmt,a.Compound):
            _require(stmt.block_items and len(stmt.block_items)==1)
            stmt=stmt.block_items[0]
        _require(isinstance(stmt,a.Assignment) and stmt.op in ('=','+=','-=','*='))
        key=ident(stmt.lvalue)
        _require(key in mutable)
        rhs=stmt.rvalue
        if stmt.op!='=':
            rhs=a.BinaryOp(stmt.op[0],a.ID(key),rhs)
        return key,rhs

    values=[]
    declarations=list(lines[:-len(outputs)])
    count=0
    while declarations:
        count+=1
        _require(count<=8)
        var=declarations.pop(0)
        if isinstance(var,a.If):
            # Resolve both arms and the predicate against the prior version.
            # A missing else keeps that version. Never rewrite a buffer store.
            key,yes=update_arm(var.iftrue)
            no=a.ID(key)
            if var.iffalse is not None:
                other,no=update_arm(var.iffalse)
                _require(other==key)
            values.append(expression(a.TernaryOp(var.cond,yes,no)))
            local_ids[key]=len(values)-1
            continue
        if plane and isinstance(var,a.Decl) and simple(var.type,'int'):
            key=integer(var)
            layout=layout_for(index(var.init))
            _require(volume or layout in ('i','j') or isinstance(layout,tuple))
            addresses[key]=layout
            continue
        _require(isinstance(var,a.Decl) and var.name and var.name not in used
                 and simple(var.type,'float') and var.quals in ([],['const']) and not var.storage
                 and not var.align and not var.funcspec)
        value=var.init
        if value is None:
            _require(not var.quals and declarations and isinstance(declarations[0],a.If))
            value=branch_value(declarations.pop(0),lambda stmt:local_value(stmt,var.name))
        # A newly declared local must not read its own uninitialized value.
        values.append(expression(value))
        local_ids[var.name]=len(values)-1
        if not var.quals:
            mutable.add(var.name)
        used.add(var.name)

    if len(outputs)>1:
        # The terminal stores can occur in any order. No expression may
        # read an output and every destination must be written exactly once.
        stores={}
        for stmt in lines[-len(outputs):]:
            _require(isinstance(stmt,a.Assignment) and isinstance(stmt.lvalue,a.ArrayRef))
            key=ident(stmt.lvalue.name)
            _require(key in slots and slots[key] in outputs and slots[key] not in stores)
            stores[slots[key]]=expression(assign(stmt,key,pos))
        _require(len(stores)==len(outputs))
        return Program(tuple(kinds),output,True,0,(),stores.pop(output),locals=tuple(values),
                       grid_stride=loop is not None,extra_stores=tuple(stores.items()))

    destination=None
    def store_value(stmt):
        nonlocal destination
        _require(isinstance(stmt.lvalue,a.ArrayRef))
        slot=index(stmt.lvalue.subscript)
        if destination is None:
            destination=slot if plane else pos
        return assign(stmt,params[output].name,destination)

    final=lines[-1]
    value=branch_value(final,store_value) if isinstance(final,a.If) else store_value(final)
    if plane:
        layouts[output]=layout_for(destination)
        dst=layouts[output]
        _require(len(dst)==3 if volume else dst in ('i','j') or isinstance(dst,tuple))
    store=expression(value)
    if plane:
        _require(all(layouts[i] for i,k in enumerate(kinds) if k=='read'))
    if pitched:
        _require(set(pitches.values())=={v[1] for v in layouts if isinstance(v,tuple)})
    return Program(tuple(kinds),output,bounded,tile,stage,store,fill,tuple(values),tuple(layouts),
                   grid_stride=loop is not None,dynamic_shared=dynamic,extra_tiles=extra_tiles,
                   updates=tuple(updates))


def _transpose(a,stage,lines,shared,output,axes,extents,immutable,integer,ident,index):
    """Prove tile[ty][tx] -> tile[tx][ty] with swapped block indices and guards."""
    barrier,first,second,finish=lines
    _require(isinstance(barrier,a.FuncCall) and ident(barrier.name)=='__syncthreads' and not barrier.args)

    def slot(node,outer,inner):
        _require(isinstance(node,a.ArrayRef) and isinstance(node.name,a.ArrayRef)
                 and ident(node.name.name)==shared and index(node.name.subscript,outer)=='threadIdx'
                 and index(node.subscript,inner)=='threadIdx')

    _require(isinstance(stage,a.Assignment) and stage.op=='=')
    slot(stage.lvalue,'y','x')
    dest={}
    for stmt in (first,second):
        if isinstance(stmt,a.Decl):
            key=integer(stmt)
            expr=stmt.init
        else:
            _require(isinstance(stmt,a.Assignment) and stmt.op=='=')
            key=ident(stmt.lvalue)
            _require(key in axes.values() and key not in immutable)
            expr=stmt.rvalue
        _require(isinstance(expr,a.BinaryOp) and expr.op=='+' and isinstance(expr.right,a.StructRef))
        axis=ident(expr.right.field)
        _require(axis in axes and axis not in dest and key not in dest.values()
                 and index(expr.right,axis)=='threadIdx')
        product=expr.left
        _require(isinstance(product,a.BinaryOp) and product.op=='*')
        other='y' if axis=='x' else 'x'
        block,dim=product.left,product.right
        if ident(block.name)=='blockDim':
            block,dim=dim,block
        _require(index(block,other)=='blockIdx' and isinstance(dim,a.StructRef)
                 and ident(dim.field) in axes and index(dim,ident(dim.field))=='blockDim')
        dest[axis]=key
    x,y=dest['x'],dest['y']
    h,w=extents[axes['y']],extents[axes['x']]
    _require(isinstance(finish,a.If) and finish.iffalse is None
             and isinstance(finish.cond,a.BinaryOp) and finish.cond.op=='&&')
    tests=set()
    for test in (finish.cond.left,finish.cond.right):
        _require(isinstance(test,a.BinaryOp) and test.op=='<')
        tests.add((ident(test.left),ident(test.right)))
    _require(tests=={(x,h),(y,w)})
    write=finish.iftrue
    if isinstance(write,a.Compound):
        _require(len(write.block_items)==1)
        write=write.block_items[0]
    _require(isinstance(write,a.Assignment) and write.op=='=' and isinstance(write.lvalue,a.ArrayRef)
             and ident(write.lvalue.name)==output)
    address=index(write.lvalue.subscript)
    _require(any(address in (('+',term,x),('+',x,term)) for term in (('*',y,h),('*',h,y))))
    slot(write.rvalue,'x','y')
    return stage.rvalue


def _reduction(a,lines,tile,shared,output,index,ident,integer,used):
    """Prove disjoint writes at each tree level and an unconditional barrier."""
    loop,finish=lines

    def literal(node,v):
        return isinstance(node,a.Constant) and node.type=='int' and node.value==str(v)

    def single(branch):
        _require(isinstance(branch,a.If) and branch.iffalse is None and isinstance(branch.cond,a.BinaryOp))
        body=branch.iftrue
        if isinstance(body,a.Compound):
            _require(len(body.block_items)==1)
            body=body.block_items[0]
        _require(isinstance(body,a.Assignment))
        return branch.cond,body

    _require(isinstance(loop.init,a.DeclList) and len(loop.init.decls)==1)
    var=loop.init.decls[0]
    stride=integer(var)
    _require(not var.quals)
    start=var.init
    if not tile or not literal(start,tile//2):
        _require(isinstance(start,a.BinaryOp) and index(start.left)=='blockDim'
                 and ((start.op=='>>' and literal(start.right,1)) or
                      (start.op=='/' and literal(start.right,2))))
    _require(isinstance(loop.cond,a.BinaryOp) and loop.cond.op=='>' and
             ident(loop.cond.left)==stride and literal(loop.cond.right,0))
    step=loop.next
    _require(isinstance(step,a.Assignment) and ident(step.lvalue)==stride and
             ((step.op=='>>=' and literal(step.rvalue,1)) or
              (step.op=='/=' and literal(step.rvalue,2))))
    _require(isinstance(loop.stmt,a.Compound) and len(loop.stmt.block_items)==2)
    branch,barrier=loop.stmt.block_items
    _require(isinstance(barrier,a.FuncCall) and ident(barrier.name)=='__syncthreads' and not barrier.args)
    condition,update=single(branch)
    _require(condition.op=='<' and index(condition.left)=='threadIdx' and ident(condition.right)==stride)

    def slot(node):
        _require(isinstance(node,a.ArrayRef) and ident(node.name)==shared)
        return index(node.subscript)

    _require(slot(update.lvalue)=='threadIdx')
    rhs=update.rvalue
    op='sum'
    if update.op=='+=':
        other=rhs
    else:
        _require(update.op=='=')
        if isinstance(rhs,a.BinaryOp):
            _require(rhs.op=='+' and slot(rhs.left)=='threadIdx')
            other=rhs.right
        else:
            _require(isinstance(rhs,a.FuncCall))
            fn=ident(rhs.name)
            # Both names are reserved before any parameter or local is bound.
            _require(fn in ('fminf','fmaxf') and len(rhs.args.exprs)==2)
            _require(slot(rhs.args.exprs[0])=='threadIdx')
            other=rhs.args.exprs[1]
            op='min' if fn=='fminf' else 'max'
    _require(slot(other) in (('+','threadIdx',stride),('+',stride,'threadIdx')))
    test,store=single(finish)
    _require(test.op=='==' and index(test.left)=='threadIdx' and literal(test.right,0))
    _require(store.op=='=' and isinstance(store.lvalue,a.ArrayRef) and ident(store.lvalue.name)==output
             and index(store.lvalue.subscript)=='blockIdx' and isinstance(store.rvalue,a.ArrayRef)
             and ident(store.rvalue.name)==shared and literal(store.rvalue.subscript,0))
    return op


def _address(layout):
    if isinstance(layout,tuple):
        direction,slot=layout
        return f'{direction}_ld{slot}'
    if layout in ('i','j'):
        return layout
    _require(layout in _VOLUME_LAYOUTS.values())
    return 'p.'+layout if len(layout)==1 else 'idx_'+layout


def _emit(node):
    op,x,*rest=node
    if op=='read':
        layout=rest[0] if rest else 'i'
        addr=_address(layout)
        return f'a{x}[{addr}]'
    if op=='scalar':
        return f'a{x}'
    if op=='local':
        return f'v{x}'
    if op=='select':
        _require(x in ('<','>','<=','>='))
        left,right,yes,no=map(_emit,rest)
        return f'(({left} {x} {right}) ? {yes} : {no})'
    if op=='literal':
        return f'{x:.16e}f'
    if op=='math':
        _require(x in _MATH and len(rest)==_ARITY.get(x,1))
        return f'{_MATH[x]}({", ".join(map(_emit,rest))})'
    if op=='neg':
        return f'(-{_emit(x)})'
    if op=='tile':
        idx={'same':'lane','reverse':'BLOCK-1-lane','next':'(lane+1)%BLOCK'}[x]
        suffix=str(rest[0]) if rest else ''
        return f'tile{suffix}[{idx}]'
    _require(op in ('+','-','*','/'))
    return f'({_emit(x)} {op} {_emit(rest[0])})'


def metal(plan,offsets=()):
    _require(not plan.dynamic_shared)
    types={'read':'device const float *','write':'device float *','size':'constant int &','scalar':'constant float &'}
    types.update(width=types['size'],height=types['size'],depth=types['size'],pitch=types['size'])
    params=', '.join(types[k]+('base' if i in offsets else 'a')+str(i)
                     for i,k in enumerate(plan.args))
    for i in offsets:
        _require(plan.args[i] in ('read','write'))
        params+=f', constant uint &offset{i}'
    rank=3 if 'depth' in plan.args else 2
    indices=(f'uint{rank} p [[thread_position_in_grid]]' if plan.layouts else
             'uint i [[thread_position_in_grid]],uint lane [[thread_index_in_threadgroup]]')
    code=['#include <metal_stdlib>','using namespace metal;',
          f'kernel void compute({params},{indices}) {{']
    for i in offsets:
        code.append(f'{types[plan.args[i]]}a{i}=base{i}+offset{i};')
    valid=f"i<uint(a{plan.args.index('size')})" if 'size' in plan.args else None
    if plan.tile and not plan.layouts:
        code.append(f'constexpr uint BLOCK={plan.tile};')
        names=['tile']+[f'tile{i+1}' for i in range(len(plan.extra_tiles))]
        code.extend(f'threadgroup float {name}[BLOCK];' for name in names)
        barrier='threadgroup_barrier(mem_flags::mem_threadgroup);'
        for dest,(entry,pad) in zip(names,((plan.stage,plan.fill),*plan.extra_tiles)):
            if entry:
                value=_emit(entry)
                if plan.bound:
                    value=f'({valid}) ? {value} : {_emit(pad)}'
                code.append(f'{dest}[lane]={value};')
        code.append(barrier)
        for writes in plan.updates:
            code.extend(f'{names[slot]}[lane]={_emit(value)};' for slot,value in writes)
            code.append(barrier)
    if plan.reduction:
        update={'sum':'tile[lane]+tile[lane+s]', 'max':'max(tile[lane],tile[lane+s])',
                'min':'min(tile[lane],tile[lane+s])'}[plan.reduction]
        # Inactive lanes participate in every barrier, including the partial final block.
        code.extend(['for(uint s=BLOCK/2; s>0; s>>=1) {',
                     f'if(lane<s) tile[lane]={update};',
                     'threadgroup_barrier(mem_flags::mem_threadgroup);','}',
                     f'if(lane==0) a{plan.output}[i/BLOCK]=tile[0];','}'])
        return '\n'.join(code)
    dst='i'
    if rank==3:
        dims={axis:f'uint(a{plan.args.index(kind)})'
              for axis,kind in zip('xyz',('width','height','depth'))}
        guard=' || '.join(f'p.{axis}>={size}' for axis,size in dims.items())
        code.append(f'if({guard}) return;')
        for layout in sorted(set(filter(None,plan.layouts))):
            if len(layout)==1:
                continue
            address='p.'+layout[0]
            for axis in layout[1:]:
                address=f'({address}*{dims[axis]}+p.{axis})'
            code.append(f'uint idx_{layout}={address};')
        dst='idx_'+plan.layouts[plan.output]
    elif plan.layouts:
        w,h=plan.args.index('width'),plan.args.index('height')
        code.extend([f'if(p.x>=uint(a{w}) || p.y>=uint(a{h})) return;',
                     f'uint i=p.y*uint(a{w})+p.x;',f'uint j=p.x*uint(a{h})+p.y;'])
        for label in sorted({v for v in plan.layouts if isinstance(v,tuple)}):
            direction,slot=label
            row,col=('y','x') if direction=='i' else ('x','y')
            code.append(f'uint {_address(label)}=p.{row}*uint(a{slot})+p.{col};')
        dst=_address(plan.layouts[plan.output])
    elif plan.bound:
        code.append(f'if(!({valid})) return;')
    for j,value in enumerate(plan.locals):
        code.append(f'const float v{j}={_emit(value)};')
    code.append(f'a{plan.output}[{dst}]='+_emit(plan.store)+';')
    for slot,value in plan.extra_stores:
        code.append(f'a{slot}[i]='+_emit(value)+';')
    return '\n'.join(code+['}'])
