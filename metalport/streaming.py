"""Scoped materialization for independent meta-device inference blocks."""
from contextlib import contextmanager,ExitStack

import torch
from .runtime import Unsupported,synchronizer


@contextmanager
def stream_blocks(blocks,load,*,device):
    """Bind load(index) at each forward, releasing it even if forward raises.

    Use an exclusively owned, eval-only module tree built on meta. Loaders
    supply complete state dictionaries already placed on the requested device.
    Tied state, custom state formats, mutable buffers and nested execution are
    outside this contract. The loader owns any persistent packed storage.
    """
    dev=torch.device(device)
    sync=synchronizer(dev)
    blocks=tuple(blocks)
    if not blocks or not callable(load) or torch.is_grad_enabled():
        raise Unsupported('Streaming requires inference, a loader and at least one block')
    templates=[]
    seen=set()
    for block in blocks:
        if not isinstance(block,torch.nn.Module):
            raise Unsupported('Expected an inference module')
        modules=list(block.modules())
        if any(m.training or id(m) in seen for m in modules):
            raise Unsupported('Expected distinct evaluation blocks')
        seen.update(map(id,modules))
        params=list(block.named_parameters(remove_duplicate=False))
        if not params or any(True for _ in block.buffers()):
            raise Unsupported('Only stateless parameter-only blocks can be streamed')
        for _,p in params:
            if type(p) is not torch.nn.Parameter or not p.is_meta or id(p) in seen:
                raise Unsupported('Expected independent meta parameters')
            seen.add(id(p))
        template=block.state_dict(keep_vars=True)
        if set(template)!=set(dict(params)) or any(template[k] is not p for k,p in params):
            raise Unsupported('Custom state dictionaries cannot be streamed')
        templates.append(template)
    busy=None

    def restore(index):
        nonlocal busy
        try:
            sync()
        finally:
            blocks[index].load_state_dict(templates[index],strict=True,assign=True)
            busy=None

    def start(index,block):
        nonlocal busy
        if busy is not None or torch.is_grad_enabled() or block.training:
            raise Unsupported('Streaming is serial and inference-only')
        template=templates[index]
        if any(p is not template[k] for k,p in block.named_parameters()):
            raise Unsupported('Block parameters changed outside the loader')
        busy=index
        try:
            values=load(index)
            if not isinstance(values,dict) or set(values)!=set(template):
                raise Unsupported('Incomplete block state')
            for k,v in values.items():
                if (type(v) is not torch.Tensor or v.shape!=template[k].shape or v.dtype!=template[k].dtype
                        or v.device.type!=dev.type or (dev.index is not None and v.device.index!=dev.index)
                        or v.layout!=torch.strided or v.is_neg() or v.requires_grad):
                    raise Unsupported('Unexpected parameter shape, dtype, device or layout')
            block.load_state_dict(values,assign=True,strict=True)
        except BaseException:
            restore(index)
            raise

    def finish(index):
        if busy==index:
            restore(index)

    with ExitStack() as stack:
        for i,block in enumerate(blocks):
            pre=block.register_forward_pre_hook(lambda m,args,i=i:start(i,m))
            stack.callback(pre.remove)
            post=block.register_forward_hook(lambda m,args,y,i=i:finish(i),always_call=True)
            stack.callback(post.remove)
        try:
            yield
        finally:
            if busy is not None:
                restore(busy)
