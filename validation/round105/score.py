import json
import re
from pathlib import Path
from statistics import median
from validation.round98.score import runtime

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round105'
prior=json.loads((ROOT/'evidence/round104/results.json').read_bytes())
assert prior['runtime']==runtime(ROOT/'.cache/round105/before')
current=runtime(ROOT)
assert current==runtime(ROOT/'.cache/round105/unpacked')
assert {k for k,v in current.items() if prior['runtime'].get(k)!=v}=={
    'cuda_binding.py','cuda_subset.py'}
for prefix in ('','wheel-'):
    assert re.search(r'Ran 407 tests .*\n\nOK\n',(OUT/(prefix+'tests.log')).read_text())
results={p.stem:json.loads(p.read_bytes()) for p in OUT.glob('*.json')}
assert results['before']['reason'].startswith('Unrecognized tensor binding')
for name in ('mpsify','TorchDevice'):
    assert results[name]['missing']=='CUDA_HOME'
base=json.loads((ROOT/'evidence/round52/results.json').read_bytes())['qwen-source']
from measure import DIGEST
assert results['before']['sha256']==DIGEST
for mode in ('source','dynamic'):
    for prefix in ('native-','native-wheel-'):
        native=results[prefix+mode]
        assert native['version']=='2.14.0' and native['mode']==mode and native['fallback']=='0'
        assert native['copies']==10 and native['exact'] and 0<native['both']<=native['pending']<=6
        assert min(native['timing'])>0 and native['calls']['stream/native_wait']==22
        start,held,cache,empty,reset=native['memory']
        assert held[0]>start[0] and held[1]==cache[1]>empty[1] and cache[0]==start[0]
        assert empty[2:]==held[2:] and reset[:2]==reset[2:]
    r=results[mode]
    model=results['qwen-'+mode]
    for data in (r,model):
        assert (data['mode'],data['device'],data['fallback'])==(mode,'mps','0')
    assert r['sha256']==DIGEST and r['rejected']==6 and r['setup_s']>0
    for data,count in ((r,52),(model,1961)):
        for op in ('cuda_subset/metal','cuda_subset/plane','cpp_extension/generated','cpp_extension/dim3'):
            assert data['calls'][op]==count
    assert [v['shape'] for v in r['rows']]==[[1,1],[13,17],[16,32],[129,513],[1025,1023]]
    for v in r['rows']:
        assert v['exact'] and v['native_max_abs']<2e-6
        assert len(v['warm'])==3 and all(len(t)==9 and min(t)>0 for t in v['warm'])
        assert v['median']==list(map(median,v['warm']))
    assert model['sha256']==base['sha256'] and model['tokens']==base['generated']
    assert model['setup']>0 and all(len(t)==4 and min(t)>0 for t in model['warm'])
    assert model['median']==list(map(median,model['warm']))
    assert len(model['errors'])==5 and max(max(v) for v in model['errors'])<1e-6
report=dict(runtime=current,host=prior['host'],tests=407,wheel_tests=407,results=results)
(ROOT/'evidence/round105/results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
print('Verified 407 source and wheel tests, two placements and four native probes')
