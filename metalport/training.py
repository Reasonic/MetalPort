"""Opt-in single-device training. Keep inference-only replacements out of the training graph."""
import torch
from torch.autograd.function import once_differentiable
from .placement import Compatibility
from .runtime import Unsupported,record


class _Border(torch.autograd.Function):
    @staticmethod
    def forward(ctx,image,grid,counts):
        from .warp import sample_flow
        if (image.ndim!=4 or grid.ndim!=4 or grid.shape[0]!=image.shape[0] or grid.size(-1)!=2
                or any(t.device!=image.device or t.dtype!=torch.float32 or t.layout!=torch.strided
                       or t.is_neg() or not 0<t.numel()<2**31 for t in (image,grid))
                or max(image.shape[2:])>2**20 or not (grid.abs()<=128).all().item()):
            raise Unsupported("Expected FP32 MPS image and bounded normalized XY grid")
        ctx.save_for_backward(image,grid)
        ctx.counts=counts
        record('training/grid_forward')
        return sample_flow(image,grid,'border')

    @staticmethod
    @once_differentiable
    def backward(ctx,grad):
        from .grid_adjoint import apply
        image,grid=ctx.saved_tensors
        dx,dg=apply(grad.resolve_neg(),image,grid,0,1,True,ctx.needs_input_grad[:2])
        # The autograd worker may not inherit the session ContextVar.
        ctx.counts['training/grid_adjoint_metal']+=1
        return dx,dg if ctx.needs_input_grad[1] else None,None


class _Training(Compatibility):
    training=True

    def __init__(self, device, root, placement, attention_math):
        # Source adapters are installed inside Compatibility.__init__.
        self.attention_math = attention_math
        super().__init__(device, root, placement)

    def validate(self,events):
        for event in events:
            if event['kind']=='adapter' and event['action'] in (
                    'FlexAttention via FX and Metal', 'FlashAttention via FX and Metal'):
                continue
            if event['kind']=='device':
                continue
            if event['kind']=='runtime' and event['action'] in (
                    'torch.nn.functional.pad','torch.nn.functional.grid_sample','torch.nn.functional.scaled_dot_product_attention',
                    'torch.autocast','torch.amp.autocast',
                    'torch.cuda.amp.autocast','torch.cuda.synchronize','torch.load',
                    'torch.cuda.manual_seed','torch.cuda.manual_seed_all','torch.cuda.empty_cache'):
                continue
            raise Unsupported("Unverified training rewrite: "+event['action'])

    def grid_sample(self,input,grid,mode='bilinear',padding_mode='zeros',align_corners=None):
        if self.device=='mps' and mode=='bilinear' and padding_mode=='border' and align_corners is True:
            if not input.is_mps or not grid.is_mps:
                raise Unsupported("Move both training operands to MPS")
            return _Border.apply(input,grid,self.counts)
        return torch.nn.functional.grid_sample(input,grid,mode,padding_mode,align_corners)


def enable(device='mps',*,root=None,placement='dynamic',attention_math=False):
    """Activate gradient-preserving CUDA placement for ordinary PyTorch and checked grid sampling."""
    if torch.is_inference_mode_enabled():
        raise Unsupported("Start training outside inference mode")
    if type(attention_math) is not bool:
        raise Unsupported("Expected a Boolean attention_math option")
    return _Training(device, root, placement, attention_math)
