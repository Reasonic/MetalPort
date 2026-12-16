"""Local opt-in dispatch for pure inference operations. No persistent tensor cache."""
from dataclasses import dataclass
from math import isfinite
from statistics import median

@dataclass(frozen=True)
class Signature:
    device: str
    software: tuple
    operation: str
    contract: tuple
    inputs: tuple

    @classmethod
    def capture(cls, device, software, operation, contract, tensors):
        """Use real strides. An opaque layout is ineligible for automatic selection."""
        specs=[]
        for t in tensors:
            stride=getattr(t,'stride',None)
            strides=stride() if callable(stride) else getattr(t,'strides',None)
            if strides is None or len(strides)!=len(t.shape):return None
            offset=getattr(t,'storage_offset',None)
            if offset is None:
                if not hasattr(t,'ctypes'):return None
                alignment=t.ctypes.data%64
            else:alignment=offset()
            specs.append((str(getattr(t,'device',device)),str(t.dtype),tuple(t.shape),tuple(strides),alignment))
        if not all((device,software,operation,contract,specs)):return None
        key=cls(str(device),tuple(software),str(operation),tuple(contract),tuple(specs))
        hash(key)
        return key

@dataclass(frozen=True)
class Trial:
    key: Signature
    reference_ms: tuple
    candidate_ms: tuple
    exact: bool
    held_out_passed: bool
    independent_models: int
    memory_passed: bool
    approximate: bool=False

    def qualified(self):
        a,b=self.reference_ms,self.candidate_ms
        return (self.key is not None and not self.approximate and self.exact and self.held_out_passed and
                self.independent_models>=2 and self.memory_passed and len(a)==len(b) and len(a)>=3 and
                all(isfinite(t) and t>0 for t in (*a,*b)) and median(a)>=1.05*median(b) and
                sum(x>y for x,y in zip(a,b))*3>=2*len(a))

def execute(mode,key,reference,candidate,trial,validate,*,allow_approximation=False):
    """Validate output metadata, placement and finiteness before returning a candidate.

    Inputs must be immutable. Use only with side-effect-free, repeatable functions.
    """
    if mode not in ('strict','optimized','experimental'):raise ValueError('Unknown policy')
    reason=None
    if mode=='strict':reason='strict'
    elif key is None or trial is None or key!=trial.key:reason='unverified contract'
    elif mode=='optimized' and not trial.qualified():reason='insufficient evidence'
    elif trial.approximate and not allow_approximation:reason='approximation disabled'
    else:
        try:
            result=candidate()
            if validate(result):return result,'candidate'
            reason='invalid output'
        except (ImportError,ValueError,RuntimeError,NotImplementedError,TypeError,OSError) as error:
            reason=type(error).__name__
    return reference(),reason
