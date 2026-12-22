"""Local autotuning for explicit, finite Triton launch configurations."""
import ast
from statistics import median
from time import perf_counter

from ..runtime import Unsupported,record
from .ir import require


def options(decorator,signature,constants,*,grid=False):
    require(isinstance(decorator,ast.Call) and ast.unparse(decorator.func)=='triton.autotune'
            and not decorator.args and len(decorator.keywords)==2,'Unsupported autotuner')
    args={kw.arg:kw.value for kw in decorator.keywords}
    require(set(args)=={'configs','key'} and isinstance(args['configs'],(ast.Tuple,ast.List)),
            'Use a literal configuration list and key')
    try:
        keys=ast.literal_eval(args['key'])
        require(type(keys) in (tuple,list) and all(type(k) is str and k in signature.parameters for k in keys))
        configs=[]
        for node in args['configs'].elts:
            require(isinstance(node,ast.Call) and ast.unparse(node.func)=='triton.Config' and len(node.args)==1,
                    'Expected explicit triton.Config calls')
            config=ast.literal_eval(node.args[0])
            require(type(config) is dict and config.keys()<=constants
                    and all(type(v) in (bool,int,float) for v in config.values()))
            for kw in node.keywords:
                require(kw.arg in ('num_warps','num_stages') and kw.arg not in config)
                val=ast.literal_eval(kw.value)
                require(type(val) is int and 1<=val<=(32 if grid and kw.arg=="num_warps" else 16))
                config[kw.arg]=val
            configs.append(config)
        require(1<=len(configs)<=(64 if grid else 16),'Invalid number of configurations')
        if grid and len(configs)>16:
            # Cap cold compilation costs on large Cartesian grids. Prefer a
            # first declared tile for each of the four smaller warp counts.
            choices={}
            for cfg in configs:
                warps=cfg.get("num_warps",4)
                if warps in (1,2,4,8):
                    choices.setdefault(warps,cfg)
            require(choices,"No small-workgroup configurations")
            configs=list(choices.values())
    except (ValueError,TypeError) as exc:
        raise Unsupported('Expected literal tuning parameters') from exc
    return configs


class Autotuner:
    def __init__(self,jit,configs):
        self.jit=jit
        self.configs=configs
        self.cache={}
        self.timings={}

    def __getitem__(self,grid):
        def launch(*args,**kwargs):
            import torch
            require(not torch.is_grad_enabled(),'Inference only')
            # Specialize by all scalar values and tensor layouts, including
            # the user key. Trials may not silently change alias semantics.
            tensors=[]
            def signature(x):
                if type(x) is torch.Tensor:
                    require(x.is_mps and x.is_contiguous() and not x.requires_grad)
                    tensors.append(x.untyped_storage().data_ptr())
                    return (x.dtype,x.shape,x.stride(),x.storage_offset())
                require(type(x) in (int,float,bool))
                return (type(x),x)
            key=(tuple(map(signature,args)),tuple((k,signature(v)) for k,v in sorted(kwargs.items())))
            require(len(tensors)==len(set(tensors)),'Autotune requires disjoint inputs')
            # A callable grid can depend on values outside the signature.
            # Resolve its geometry once per configuration, including on hits.
            def geometry(cfg):
                try:
                    return self.jit.geometry(grid,args,{**kwargs,**cfg})
                except Unsupported:
                    return None
            grids=tuple(geometry(cfg) for cfg in self.configs)
            key=(key,grids)
            def invoke(index,trial=False):
                require(grids[index] is not None,'Invalid candidate grid')
                config=self.configs[index]
                require(not config.keys() & kwargs.keys(),'Conflicting specialization')
                opts={**kwargs,**config}
                if hasattr(self.jit, "tile_trial"):
                    if trial:
                        return self.jit.tile_trial(grids[index], args, opts)
                    return self.jit[grids[index]](*args, **opts)
                compiled,shape,bound=self.jit.prepare(grids[index],args,opts)
                if not trial:
                    return compiled[shape](*args,**opts)
                buffers=[]
                reset=[]
                inplace=False
                for name,(role,_) in zip([n for n in bound if n not in compiled.constants],compiled.kernel.parameters,strict=True):
                    require(role!='atomic','Atomic autotuning requires explicit ordering')
                    if role in ('write','inout'):
                        inplace |= role=="inout"
                        source=bound[name]
                        require(source.is_contiguous(),'Tuning requires contiguous output storage')
                        bound[name]=torch.empty_like(source)
                        buffers.append(bound[name])
                        reset.append((bound[name],source))
                params=[x for n,x in bound.items() if n not in compiled.constants]
                times=[]
                for _ in range(4):
                    for scratch,source in reset:
                        scratch.copy_(source)
                    torch.mps.synchronize()
                    start=perf_counter()
                    compiled.kernel.launch(shape,(compiled.kernel.warps*32,),params,full=not inplace)
                    torch.mps.synchronize()
                    times.append(perf_counter()-start)
                return median(times[1:]),buffers

            if key not in self.cache:
                scores=[]
                gold=None
                for i in range(len(self.configs)):
                    try:
                        cost,outputs=invoke(i,trial=True)
                    except Unsupported:
                        record('compiler/tuning_rejected')
                        continue
                    if gold is None:
                        gold=outputs
                    require(len(outputs)==len(gold) and all(torch.equal(a,b) for a,b in zip(outputs,gold)),
                            'Autotune candidates disagree')
                    scores.append((cost,i))
                    record('compiler/tuning_trial')
                require(scores,'No valid autotune configuration')
                if len(self.cache)>=32:
                    self.cache.clear()
                    self.timings.clear()
                self.timings[key]=scores
                self.cache[key]=min(scores)[1]
            else:
                record('compiler/tuning_hit')
            return invoke(self.cache[key])
        return launch
