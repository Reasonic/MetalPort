import json
import re
from pathlib import Path
from statistics import median
from validation.round98.score import runtime

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round101'
prior=json.loads((ROOT/'evidence/round100/results.json').read_bytes())
assert prior['runtime']==runtime(ROOT/'.cache/round101/before')
current=runtime(ROOT)
assert current==runtime(ROOT/'.cache/round101/unpacked')
assert {k for k,v in current.items() if prior['runtime'].get(k)!=v}=={
    'pair_plan.py','pair_rows.py','vector_plan.py','vector.py'}
for prefix in ('','wheel-'):
    assert re.search(r'Ran 394 tests .*\n\nOK\n',(OUT/(prefix+'tests.log')).read_text())
results={p.stem:json.loads(p.read_bytes()) for p in OUT.glob('*.json')}
assert results['before']['review']>0
for name in ('mpsify','TorchDevice'):
    assert results[name]['missing']=='triton'
base=json.loads((ROOT/'evidence/round52/results.json').read_bytes())['qwen-source']
ratios={}
for mode in ('source','dynamic'):
    op=results[mode]
    model=results['qwen-'+mode]
    for r in (op,model):
        assert (r['mode'],r['device'],r['fallback'])==(mode,'mps','0')
    assert op['calls']['triton.pairs/metal']==252 and op['rejected']==6
    assert op['sha256']=='263576853c98d5f164faba2bb22a45f69721ee2102a9338f677a548fab1ced5b'
    rows=op['rows']
    assert len(rows)==42 and {r['sign'] for r in rows}=={1.,-1.}
    for row in rows:
        assert row['median']==list(map(median,row['warm'])) and all(min(v)>0 for v in row['warm'])
        assert row['l2']<{'torch.float32':2e-6,'torch.float16':.0005,'torch.bfloat16':.004}[row['dtype']]
    ratios[mode]=median(row['median'][0]/row['median'][1] for row in rows)
    assert model['sha256']==base['sha256'] and model['tokens']==base['generated']
    assert model['calls']['triton.pairs/metal']==model['calls']['rotary.halves/metal']==960
    assert model['median']==list(map(median,model['warm']))
    for values in (model['logits'],model['kv']):
        assert all(len(v)==5 for v in values) and max(values[1])<1e-4 and max(values[2])==0
report=dict(runtime=current,host=prior['host'],tests=394,wheel_tests=394,ratios=ratios,results=results)
(ROOT/'evidence/round101/results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
print(ratios)
