"""Opt-in RMSNorm and interleaved rotary encoding for MLX. Inputs must be finite."""
import platform
from .policy import Signature, execute

def prepared(mx,x,w,c,s):
    """Canonicalize to row-major storage before binding a device-specific decision."""
    values=tuple(mx.contiguous(t) for t in (x,w,c,s))
    specs=[]
    for t in values:
        stride=1
        strides=[]
        for n in reversed(t.shape):
            strides.append(stride)
            stride*=n
        specs.append((str(t.dtype),tuple(t.shape),tuple(reversed(strides))))
    info=mx.device_info()
    chip=info.get("device_name")
    if not chip or mx.default_device()!=mx.gpu:return values,None
    key=Signature(chip,(platform.mac_ver()[0],mx.__version__),'rms_rope_v1',
                  ('interleaved',1e-6,'BTHD','fp16_before_weight','rounded_products'),tuple(specs))
    return values,key

def dispatch(mx,inputs,reference,*,mode='strict',trial=None):
    """The reference is a zero-argument closure over the original inputs."""
    if mode=='strict' or trial is None:
        return execute(mode,None,reference,None,trial,None)
    from .bench.fusion import rounded
    arrays,key=prepared(mx,*inputs)
    x,w,c,s=arrays
    def valid(y):
        if y.dtype!=x.dtype or y.ndim!=4 or y.shape[:2]!=x.shape[:2] or y.size!=x.size:return False
        if y.shape[-1]!=2*c.shape[-1]:return False
        return bool(mx.all(mx.isfinite(y)).item())
    return execute(mode,key,reference,lambda:rounded(x,w,c,s,separate=True),trial,valid)
