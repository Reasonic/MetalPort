import json
import re
from pathlib import Path
from statistics import median
from validation.round98.score import runtime

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round111'
prior=json.loads((ROOT/'evidence/round110/results.json').read_bytes())
assert prior['runtime']==runtime(ROOT/'.cache/round111/before')
current=runtime(ROOT)
assert current==runtime(ROOT/'.cache/round111/unpacked')
assert {k for k,v in current.items() if prior['runtime'].get(k)!=v}=={
    'infer_paged.py','infer_paged.metal'}
for prefix in ('','wheel-'):
    assert re.search(r'Ran 442 tests .*\n\nOK\n',(OUT/(prefix+'tests.log')).read_text())
results={p.stem:json.loads(p.read_bytes()) for p in OUT.glob('*.json')}
assert results['before']['rejected']==2
for name in ('mpsify','TorchDevice'):
    assert results[name]['missing']=='flashinfer'
base=json.loads((ROOT/'evidence/round52/results.json').read_bytes())['qwen-source']
ratios={}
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
    assert r['calls']['flashinfer/paged_prefill_plan']==72 and r['calls']['flashinfer/paged_prefill_metal']==360
    rows=r['rows']
    assert len(rows)==72 and len({(x['layout'],x['packed'],x['dtype'],x['size'],x['bits'],tuple(x['lengths'])) for x in rows})==72
    assert {v['causal'] for v in rows}=={True,False}
    assert r['calls']['flashinfer/paged_bool_mask']==240 and r['calls']['flashinfer/paged_packed_mask']==120
    assert all((len(v['counts'])==1)==v['bits'] for v in rows)
    assert sum(v['bits'] for v in rows)==24
    assert model['calls']['flashinfer/paged_bool_mask']==840
    assert model['calls']['flashinfer/paged_packed_mask']==120
    assert model['calls']['flashinfer/packbits']==5
    assert any(v['counts'][0]>v['lengths'][0] and v['causal'] for v in rows)
    for v in rows:
        assert v['l2']<(.00006 if v['dtype']=='torch.float32' else .004) and v['plan_ms']>0
        assert v['median']==list(map(median,v['warm'])) and all(min(t)>0 for t in v['warm'])
    ratios[mode]=median(v['median'][0]/v['median'][1] for v in rows)
    assert model['sha256']==base['sha256'] and model['tokens']==base['generated']
    assert model['calls']['flashinfer/paged_prefill_plan']==40 and model['calls']['flashinfer/paged_prefill_metal']==960
    assert model['median']==list(map(median,model['warm']))
    assert len(model['errors'])==5 and max(max(v) for v in model['errors'])<1e-4
report=dict(interface_sha256='9ad9a2c1a5cd3b5062040f497d282afd4ee0f4adcd5732fe07a80fe9c373b392',
            runtime=current,host=prior['host'],tests=442,wheel_tests=442,ratios=ratios,results=results)
(ROOT/'evidence/round111/results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
print(ratios)
