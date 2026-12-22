"""Compile runtime CuPy modules, including named C++ template instantiations."""
from functools import lru_cache
import re

from .frontend import clang,_source,from_llvm
from .ir import require


def defines(options):
    require(type(options) is tuple and len(options)<=32,'Invalid compiler options')
    definitions={}
    modes=[f for f in options if type(f) is str and f in ("--fmad=true","--fmad=false")]
    require(len(modes)<=1,"Conflicting multiply-add options")
    for flag in options:
        require(type(flag) is str,'Expected string options')
        if flag in ('--std=c++14','-std=c++14','--std=c++17','-std=c++17','--fmad=false','--fmad=true'):
            continue
        if flag in ('-D__CUDA_NO_HALF_OPERATORS__','-D__CUDA_NO_HALF_CONVERSIONS__','-D__CUDA_NO_HALF2_OPERATORS__'):
            require(flag[2:] not in definitions,'Repeated compiler option')
            definitions[flag[2:]]='1'
            continue
        m=re.fullmatch(r'(?:-D|--define-macro=)([A-Za-z][A-Za-z_0-9]{0,62})(?:=(float|half|int|-?(?:0|[1-9][0-9]{0,8})(?:[.][0-9]{1,9}[fF]?)?))?',flag)
        require(m and m[1] not in definitions,'Unsupported or repeated compiler options')
        definitions[m[1]]=m[2] or '1'
    pragma = "#pragma clang fp contract(fast)\n" if modes==["--fmad=true"] else ""
    return pragma+''.join(f'#define {key} {value}\n' for key,value in definitions.items())


def preprocess(code,options):
    # Some CuPy wrappers unconditionally add the CUDA SDK search paths.
    # They have no effect on self-contained kernels. Never pass them to
    # Clang or read those directories. Reject any actual header lookup.
    if type(options) is tuple and any(type(f) is str and f.startswith('-I') for f in options):
        require(len(options)<=32 and type(code) is str and '#' not in code and '%:' not in code and '??=' not in code,
                'Include options require self-contained source')
        options=tuple(f for f in options if not (type(f) is str and
                      re.fullmatch(r'-I ?/usr/local/cuda(?:-\d{1,2}\.\d{1,2})?/?(?:/include)?',f)))
    if type(options) is tuple and options==('-use_fast_math',):
        # Precision-preserving translation of the NVRTC optimization hint.
        options=()
    return defines(options)+_source(code)


@lru_cache(maxsize=16)
def module(code,options,names):
    source=preprocess(code,options)
    # Ask Clang to instantiate each name and resolve the mangled symbol.
    # Only qualified identifiers and simple type/integer arguments are legal.
    for i,expression in enumerate(names):
        require(type(expression) is str and len(expression)<256 and
                re.fullmatch(r'(?:[A-Za-z_]\w*::)*[A-Za-z_]\w*(?:<[ A-Za-z0-9_,:]+>)?',expression,re.ASCII),
                'Unsupported name expression')
        source+=f'\n__device__ auto mp_instantiation_{i} = &{expression};\n'
    dialects=[flag.split('=')[1] for flag in options if flag.startswith(('-std=','--std='))]
    require(len(dialects)<=1,'Conflicting language options')
    llvm=clang(source,standard=14 if dialects==['c++14'] else 17)
    symbols={}
    for i,name in enumerate(names):
        match=re.search(rf'^@mp_instantiation_{i} = [^\n]*?global ptr @([A-Za-z_0-9.$]+),',llvm,re.M)
        require(match,'Unresolved template entry')
        symbols[name]=match[1]
    return llvm,symbols


def raw_kernel(code,name,options):
    llvm,_=module(code,options,())
    return raw_entry(llvm,name)


def entries(module):
    """Enumerate defined kernels, preserving explicitly requested aliases."""
    from llvmlite import binding as llvm
    text,symbols=module
    with llvm.create_context() as context, llvm.parse_assembly(text,context=context) as unit:
        unit.verify()
        names={fn.name for fn in unit.functions if not fn.is_declaration
               and 'ptx_kernel void ' in str(fn).split('{',1)[0]}
    require(names and len(names)<=32 and set(symbols.values())<=names,
            'Expected one to 32 defined kernels')
    return (*symbols,*sorted(names-set(symbols.values())))


def raw_entry(text, name):
    """Keep the verified ABI decision local to each CuPy launch."""
    from .specialize import nullable

    require(type(name) is str, "Expected a kernel name")
    if nullable(text,name):
        return text,name
    from dataclasses import replace
    from ..runtime import Unsupported
    try:
        program=from_llvm(text,name)
    except Unsupported as exc:
        if str(exc)!='Mixed access or conflicting element types':
            raise
        from .specialize import typed_variants
        typed_variants(text,name)
        return text,name
    header=re.search(r'^define [^\n]*ptx_kernel void @'+re.escape(name)+r'\(([^\n]*)\) [^\n]*\{$',text,re.M)
    if header:
        refs=tuple(map(int,re.findall(r'ptr [^,%]*?\bnonnull\b[^,%]*?dereferenceable\(4\) %(\d+)\b',header[1])))
        if refs:
            return replace(program,scalar_refs=refs)
    return program
