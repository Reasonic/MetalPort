import json
import re
from pathlib import Path
from statistics import median
from validation.round98.score import runtime

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round106'
prior=json.loads((ROOT/'evidence/round105/results.json').read_bytes())
assert prior['runtime']==runtime(ROOT/'.cache/round106/before')
current=runtime(ROOT)
assert current==runtime(ROOT/'.cache/round106/unpacked')
assert {k for k,v in current.items() if prior['runtime'].get(k)!=v}=={
    'cuda_subset.py','vector_plan.py'}
for prefix in ('','wheel-'):
    assert re.search(r'Ran 411 tests .*\n\nOK\n',(OUT/(prefix+'tests.log')).read_text())
results={p.stem:json.loads(p.read_bytes()) for p in OUT.glob('*.json')}
assert results['before']['cuda_rejected'] and results['before']['review']>0
for name in ('mpsify','TorchDevice'):
    assert results[name]['missing']==['cupy','triton']
from fixtures import CUDA,HOST,DECL,TRITON
import hashlib
digest=hashlib.sha256((CUDA+HOST+DECL+TRITON).encode()).hexdigest()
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
    model=results['classify-'+mode]
    for data in (r,model):
        assert (data['mode'],data['device'],data['fallback'])==(mode,'mps','0')
    assert r['source_sha256']==digest and min(model['setup_s'],r['setup_s'])>0
    assert r['calls']['cuda_subset/metal']==144 and r['calls']['cpp_extension/generated']==72
    assert r['calls']['triton.pointwise/torch']==80
    assert [v['n'] for v in r['rows']]==[230400,53760,1,119,128,153,4071,1048575]
    assert [v['tag'] for v in r['rows']]==['wan','hunyuan']+['synthetic']*6
    for v in r['rows']+[model]:
        assert v['exact'] and v['median']==list(map(median,v['warm']))
        count,reps=(3,6) if v is model else (4,8)
        assert len(v['warm'])==count and all(len(t)==reps and min(t)>0 for t in v['warm'])
        assert len(v['first'])==count and min(v['first'])>0
    assert model['sites']==35 and model['invocations']==[0,245,245]
    assert model['calls']['cpp_extension/generated']==model['calls']['triton.pointwise/torch']==245
    for key in ('hashes','logits_sha256','top5'):
        assert model[key]==results['classify-source'][key]
report=dict(runtime=current,host=prior['host'],tests=411,wheel_tests=411,results=results)
(ROOT/'evidence/round106/results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
print('Verified 411 source and wheel tests, two placements and four native probes')
