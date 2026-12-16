"""Check whether a comparison adapter can execute the same lifetime caller."""
import json
import os
import sys
from validation.round41.segment import competitor

assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
mode=sys.argv[1]
competitor(mode)
import torch
from measure import DEST,OUT,CALLER
assert (DEST/'lifetime67.py').read_text()==CALLER
sys.path.insert(0,str(DEST))
import lifetime67

with torch.inference_mode():
    a=torch.linspace(-1.,1.,4096).reshape(64,64).to('mps')
    phase='context'
    try:
        z,event,queue=lifetime67.compute(a,a)
        phase='completion'
        queue.synchronize()
        assert event.query() and z.is_mps
        torch.testing.assert_close(z,torch.nn.functional.silu(a@a))
    except (RuntimeError,AssertionError,AttributeError,TypeError,ValueError) as exc:
        record=dict(adapter=mode,stage=phase,error=type(exc).__name__)
    else:
        record=dict(adapter=mode,stage='numeric_pass',timing_verified=False)
    (OUT/(mode+'.json')).write_text(json.dumps(record,indent=2)+'\n')
    print(record)
