"""Run a previous generation harness with its own runtime and matched inference settings."""
from pathlib import Path
import json
import sys

import metalport

ROOT=Path(__file__).resolve().parents[2]
if __name__=='__main__':
    version=int(sys.argv[1])
    mode=sys.argv[2]
    assert version in (107,111) and mode in ('source','dynamic')
    prior=ROOT/f'.cache/round{version+1}/before'
    assert Path(metalport.__file__).resolve().parent==prior/'metalport'
    sys.path.append(str(ROOT))
    from validation.round98.score import runtime
    assert runtime(prior)==json.loads((ROOT/f'evidence/round{version}/results.json').read_bytes())['runtime']
    sys.path.insert(0,str(ROOT/f'validation/round{version}'))
    from generate import run
    result=run(mode)
    (ROOT/f'outputs/round112/round{version}-{mode}.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
