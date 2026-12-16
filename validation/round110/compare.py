"""Run the same pinned Liger workload on two isolated, hash-checked runtimes."""
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round110'
sys.path.insert(0,str(ROOT/'validation/round109'))
sys.path.append(str(ROOT))
import metalport
from validation.round98.score import runtime
import measure
import classify


if __name__=='__main__':
    mode,variant=sys.argv[1:]
    base=ROOT/'.cache/round110/before' if variant=='before' else ROOT
    assert variant in ('before','after')
    assert Path(metalport.__file__).resolve().parent==base/'metalport'
    if variant=='before':
        assert runtime(base)==json.loads((ROOT/'evidence/round109/results.json').read_bytes())['runtime']
    else:
        assert runtime(base)==runtime(ROOT/'.cache/round110/unpacked')
    for name,probe in (('operator',measure),('classifier',classify)):
        # Fresh import for the placement hook in the second session.
        sys.modules.pop('loss109',None)
        result=probe.run(mode)
        print(mode,variant,name,result['calls'])
        (OUT/f'{name}-{mode}-{variant}.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
