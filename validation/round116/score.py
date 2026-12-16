import json
import re
from pathlib import Path
from statistics import median
from validation.round98.score import runtime

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round116'
prior=json.loads((ROOT/'evidence/round115/results.json').read_bytes())
assert prior['runtime']==runtime(ROOT/'.cache/round116/before')
current=runtime(ROOT)
assert current==runtime(ROOT/'.cache/round116/unpacked')
assert {k for k,v in current.items() if prior['runtime'].get(k)!=v}=={
    'infer_paged.py','infer_paged.metal'}
for prefix in ('','wheel-'):
    assert re.search(r'Ran 462 tests .*\n\nOK\n',(OUT/(prefix+'tests.log')).read_text())
results={p.stem:json.loads(p.read_bytes()) for p in OUT.glob('*.json')}
assert prior['greedy_matches_per_mode']==48
assert not (set(results)-{'mpsify','TorchDevice','source','dynamic'}-{
    stem+'-'+mode for mode in ('source','dynamic')
    for stem in ('native','native-wheel','compare','stress','qwen-bfloat16','qwen-float32')})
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
    assert (r['mode'],r['device'],r['fallback'])==(mode,'mps','0')
    assert r['calls']['flashinfer/batch_plan']==72 and r['calls']['flashinfer/batch_decode_metal']==360
    assert r['calls']['flashinfer/split_decode']==120
    assert len(r['rows'])==72
    assert len({(v['size'],tuple(v['lengths']),v['dtype'],v['layout'],v['packed']) for v in r['rows']})==72
    for v in r['rows']:
        assert v['l2']<(.00006 if v['dtype']=='torch.float32' else .004) and v['plan_ms']>0
        assert v['median']==list(map(median,v['warm'])) and all(min(t)>0 and len(t)==4 for t in v['warm'])
    compare=results['compare-'+mode]
    assert compare['mode']==mode and compare['fallback']=='0' and compare['device']=='mps'
    assert compare['calls']['flashinfer/batch_decode_metal']==360 and compare['calls']['flashinfer/split_decode']==160
    assert not any(k.startswith('attention/') for k in compare['calls'])
    assert len(compare['rows'])==18
    for v in compare['rows']:
        assert max(v['relative'][1:])<.004 and v['median']==list(map(median,v['warm']))
        assert len(v['warm'])==3 and all(len(t)==9 and min(t)>0 for t in v['warm'])
    ratios[mode]=median(v['median'][1]/v['median'][2] for v in compare['rows'] if v['n']>=256)
    stress=results['stress-'+mode]
    assert stress['mode']==mode and stress['fallback']=='0' and stress['device']=='mps'
    assert len(stress['rows'])==40
    for j in range(4):
        group=[v for v in stress['rows'] if v['path']==j]
        assert len(group)==10 and all(v['finite'] for v in group)
        assert len({tuple(v['digest']) for v in group})==1
    for name in ('bfloat16','float32'):
        model=results['qwen-'+name+'-'+mode]
        assert (model['mode'],model['device'],model['fallback'])==(mode,'mps','0')
        assert model['sha256']==base['sha256'] and model['dtype']=='torch.'+name
        assert model['calls']['flashinfer/batch_plan']==80 and model['calls']['flashinfer/batch_decode_metal']==1920
        assert model['calls']['flashinfer/split_decode']==960
        assert model['median']==list(map(median,model['warm'])) and all(len(t)==4 for t in model['warm'])
        assert len(model['repeats'])==15 and len(model['tokens'])==3
        assert all(v['tokens']==model['tokens'][0] and all(v['exact']) for v in model['repeats'])
        assert len(model['tokens'][0])==8
        if name=='bfloat16':
            assert all(v['tokens']==model['tokens'][0] for v in stress['rows'])
        limit=.04 if name=='bfloat16' else .0001
        assert max(model['delta'])<limit
        assert all(max(v)<limit for group in model['errors'] for v in group)
        print(mode,name,model['median'],model['errors'][1][0],model['setup'],model['prefill'])
report=dict(runtime=current,host=prior['host'],tests=462,wheel_tests=462,ratios=ratios,
            results=results)
(ROOT/'evidence/round116/results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
