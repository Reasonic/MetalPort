"""Offline import check with each pinned competitor in a clean process."""
import json
import os
import sys

from validation.round41.segment import competitor

if __name__=='__main__':
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    mode=sys.argv[1]
    competitor(mode)
    from r1 import ROOT
    from data import weights, SRC
    OUT=ROOT/"outputs/round68"
    weights()
    sys.path.insert(0,str(SRC))
    try:
        import model
    except ModuleNotFoundError as exc:
        assert exc.name=='triton'
        result=dict(adapter=mode,stage='import',missing=exc.name)
        (OUT/f'{mode}.json').write_text(json.dumps(result,indent=2)+'\n')
        print(result)
    else:
        raise AssertionError('Import succeeded, run the matched forward comparison')
