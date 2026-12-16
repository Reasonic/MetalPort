import json
import re
from pathlib import Path
from statistics import median
from validation.round98.score import runtime

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round103'
prior=json.loads((ROOT/'evidence/round102/results.json').read_bytes())
assert prior['runtime']==runtime(ROOT/'.cache/round103/before')
current=runtime(ROOT)
assert current==runtime(ROOT/'.cache/round103/unpacked')
assert {k for k,v in current.items() if prior['runtime'].get(k)!=v}=={
    'row_fusion.py','vector_plan.py','vector.py'}
for prefix in ('','wheel-'):
    assert re.search(r'Ran 399 tests .*\n\nOK\n',(OUT/(prefix+'tests.log')).read_text())
results={p.stem:json.loads(p.read_bytes()) for p in OUT.glob('*.json')}
from programs import programs,SEED
assert results['before']['review']>0
for name in ('mpsify','TorchDevice'):
    assert results[name]['missing']==['triton','cupy']
ratios={}
assert results['source']['sha256']==results['dynamic']['sha256']
for mode in ('source','dynamic'):
    r=results[mode]
    assert (r['mode'],r['device'],r['fallback'])==(mode,'mps','0')
    assert r['rejected']==120 and r['seed']==SEED
    c=r['calls']
    assert c['triton.pointwise/metal']==360 and c['cuda_subset/metal']==720
    assert c['cpp_extension/generated']==360
    rows=r['rows']
    assert len(rows)==72 and len(set(str(v['spec']) for v in rows))==24
    for i,spec in enumerate(programs()):
        batch=rows[3*i:3*i+3]
        assert len(set(v['n'] for v in batch))==3
        for v in batch:
            assert v['spec']==json.loads(json.dumps(spec)) and v['index']==i and max(v['errors'])<3e-6
            assert v['median']==list(map(median,v['warm'])) and all(min(t)>0 for t in v['warm'])
    ratios[mode]=[median(v['median'][0]/v['median'][i] for v in rows) for i in range(1,4)]
report=dict(runtime=current,host=prior['host'],tests=399,wheel_tests=399,ratios=ratios,results=results)
(ROOT/'evidence/round103/results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
print(ratios)
