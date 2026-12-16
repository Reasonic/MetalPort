import json
import re
from pathlib import Path
from statistics import median
from validation.round98.score import runtime

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round102'
prior=json.loads((ROOT/'evidence/round101/results.json').read_bytes())
assert prior['runtime']==runtime(ROOT/'.cache/round102/before')
current=runtime(ROOT)
assert current==runtime(ROOT/'.cache/round102/unpacked')
assert {k for k,v in current.items() if prior['runtime'].get(k)!=v}=={
    'pair_plan.py','pair_rows.py','vector_plan.py','vector.py'}
for prefix in ('','wheel-'):
    assert re.search(r'Ran 396 tests .*\n\nOK\n',(OUT/(prefix+'tests.log')).read_text())
results={p.stem:json.loads(p.read_bytes()) for p in OUT.glob('*.json')}
assert results['before']['review']>0
for name in ('mpsify','TorchDevice'):
    assert results[name]['missing']=='triton'
ratios={}
for mode in ('source','dynamic'):
    op=results[mode]
    assert (op['mode'],op['device'],op['fallback'])==(mode,'mps','0')
    assert op['calls']['triton.sections/metal']==216 and op['rejected']==14
    assert op['sha256']=='5901fdeca8ad4e5b4836cb4a918226203a9fe7be8c309290c4d02d4be16154d3'
    rows=op['rows']
    assert len(rows)==36 and {r['inverse'] for r in rows}=={False,True}
    for row in rows:
        assert row['median']==list(map(median,row['warm'])) and all(min(v)>0 for v in row['warm'])
        assert row['l2']<{'torch.float32':2e-6,'torch.float16':.0006,'torch.bfloat16':.005}[row['dtype']]
    ratios[mode]=median(row['median'][0]/row['median'][1] for row in rows)
report=dict(runtime=current,host=prior['host'],tests=396,wheel_tests=396,ratios=ratios,results=results)
(ROOT/'evidence/round102/results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
print(ratios)
