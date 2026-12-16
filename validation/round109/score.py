import json
from pathlib import Path
from statistics import median
import sys
from validation.round98.score import runtime

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round109'
BASE=ROOT/'.cache/round109'
DEST=ROOT/'evidence/round109'
previous=json.loads((ROOT/'evidence/round108/host.json').read_bytes())
assert previous['runtime']==runtime(BASE/'before')
current=runtime(ROOT)
assert current==runtime(BASE/'unpacked')
assert {k for k,v in current.items() if previous['runtime'].get(k)!=v}=={'vector.py','vector_plan.py'}


def read(name):
    return json.loads((OUT/f'{name}.json').read_bytes())


device=sys.argv[1]
assert device in ('cpu','mps')
prefix='cpu-' if device=='cpu' else ''
results={'before':read('before')}
assert results['before']['review']>0
for kind in ('source','wheel'):
    if device=='cpu':
        log=(OUT/f'subset-{kind}.log').read_text()
        assert 'Ran 42 tests' in log and 'OK (skipped=12)' in log
    else:
        log=(OUT/('tests.log' if kind=='source' else 'wheel-tests.log')).read_text()
        assert 'Ran 435 tests' in log and '\nOK\n' in log
for mode in ('source','dynamic'):
    for model in (True,False):
        name=('classify-' if model else '')+prefix+mode
        data=results[name]=read(name)
        assert (data['device'],data['fallback'],data['mode'])==(device,'0',mode)
        assert data['sha256']==results['before']['sha256'] and data['setup_s']>0
        assert data['calls']['triton.rows/loop']==(14 if model else 180)
        assert len(data['rows'])==(2 if model else 36)
        if model:
            assert data['forward_s']>0 and data['top5']==previous['top5']
        else:
            assert len({(v['width'],v['log'],v['dtype']) for v in data['rows']})==36
        for v in data['rows']:
            assert v['l2']<{'torch.float16':.002,'torch.bfloat16':.006}.get(v.get('dtype'),2e-6)
            assert v['median']==list(map(median,v['warm'])) and min(v['first'])>0
            assert all(len(t)==(6 if model else 4) and min(t)>0 for t in v['warm'])
    if device=='mps':
        for pre in ('native-','native-wheel-'):
            name=pre+mode
            n=results[name]=read(name)
            assert n['version']=='2.14.0' and n['mode']==mode and n['fallback']=='0'
            assert n['exact'] and n['copies']==10 and 0<n['both']<=n['pending']<=6
            assert n['calls']['stream/native_wait']==22 and min(n['timing'])>0
            start,held,cache,empty,reset=n['memory']
            assert held[0]>start[0] and held[1]==cache[1]>empty[1] and cache[0]==start[0]
            assert empty[2:]==held[2:] and reset[:2]==reset[2:]
if device=='mps':
    for name in ('mpsify','TorchDevice'):
        results[name]=read(name)
        assert results[name]['missing']=='triton'
report=dict(device=device,runtime=current,tests_per_tree=30 if device=='cpu' else 435,
            skipped_per_tree=12 if device=='cpu' else 0,results=results)
(DEST/('cpu.json' if device=='cpu' else 'results.json')).write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
print(device,'validated')
