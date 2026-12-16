import json
import re
from pathlib import Path
from statistics import median
from validation.round98.score import runtime

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round113'
prior=json.loads((ROOT/'evidence/round112/results.json').read_bytes())
assert prior['runtime']==runtime(ROOT/'.cache/round113/before')
current=runtime(ROOT)
assert current==runtime(ROOT/'.cache/round113/unpacked')
assert {k for k,v in current.items() if prior['runtime'].get(k)!=v}=={
    'cuda_binding.py','cuda_subset.py','cuda_pair.py'}
for prefix in ('','wheel-'):
    assert re.search(r'Ran 450 tests .*\n\nOK\n',(OUT/(prefix+'tests.log')).read_text())
results={p.stem:json.loads(p.read_bytes()) for p in OUT.glob('*.json')}
assert results['before']['reason'].startswith('Unrecognized tensor binding')
for name in ('mpsify','TorchDevice'):
    assert results[name]['missing']=='CUDA_HOME'
from measure import OTHER
assert results['before']['sha256']==OTHER==prior['results']['source']['unsupported_gelu']
digest=json.loads((ROOT/'ports.lock.json').read_bytes())['siglip']['files']['model.safetensors']['digest']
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
    model=results['siglip-'+mode]
    for data,count in ((r,70),(model,125)):
        assert (data['mode'],data['device'],data['fallback'])==(mode,'mps','0')
        assert data['sha256']==OTHER and data['setup_s']>0
        calls=data['calls']
        assert calls['cuda_subset/metal']==calls['cpp_extension/generated']==count*2
        assert calls['cpp_extension/allocate']==calls['cpp_extension/out']==count
    assert r['rejected']==8 and [v['n'] for v in r['rows']]==[1,255,256,257,3073,602112,1048575]
    for v in r['rows']:
        assert v['exact_pair'] and max(v['max_abs'])<2e-6
    for v in r['rows']+[model]:
        assert v['median']==list(map(median,v['warm'])) and min(v['first'])>0
        assert len(v['warm'])==3 and all(len(t)==(4 if v is model else 9) and min(t)>0 for t in v['warm'])
    assert model['sites']==25 and model['weights']==digest
    assert model['ranking']==[[1,0,2],[0,2,1]]
    assert model['photos']==results['siglip-source']['photos']
    assert len(model['errors'])==2 and all(len(t)==5 for t in model['errors'])
    assert max(max(e) for t in model['errors'] for e in t)<1e-4
report=dict(runtime=current,host=prior['host'],tests=450,wheel_tests=450,results=results)
(ROOT/'evidence/round113/results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
print('Verified 450 source and wheel tests, two placements and four native probes')
