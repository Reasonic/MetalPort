import json
import re
from pathlib import Path
from statistics import median
from validation.round98.score import runtime

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round117'
prior=json.loads((ROOT/'evidence/round116/results.json').read_bytes())
assert prior['runtime']==runtime(ROOT/'.cache/round117/before')
current=runtime(ROOT)
assert current==runtime(ROOT/'.cache/round117/unpacked')
assert {k for k,v in current.items() if prior['runtime'].get(k)!=v}=={
    'infer_paged.py','infer_paged.metal','sdpa_layout.py'}
for prefix in ('','wheel-'):
    assert re.search(r'Ran 466 tests .*\n\nOK\n',(OUT/(prefix+'tests.log')).read_text())
results={p.stem:json.loads(p.read_bytes()) for p in OUT.glob('*.json')}
assert len(results)==17
for mode in ('source','dynamic','mpsify','TorchDevice'):
    report=results['compare-'+mode]
    assert report['mode']==mode and report['fallback']=='0' and report['device']=='mps'
    assert len(report['rows'])==6
    for r,ref in zip(report['rows'],results['compare-source']['rows']):
        assert r['digest']==ref['digest'] and r['median']==median(r['warm'])
        assert len(r['warm'])==9 and min(r['warm'])>0 and r['first']>0
        assert len(r['errors'])==10 and r['passed']==all(x is not None and x<.012 for x in r['errors'])
        if mode in ('source','dynamic'):
            assert r['passed'] and max(r['errors'])<.004
    print(mode,'passing',sum(v['passed'] for v in report['rows']))
for mode in ('before','source','dynamic'):
    probe=results['probe-'+mode]
    assert probe['mode']==mode and probe['fallback']=='0' and probe['device']=='mps'
    assert len(probe['rows'])==12
    for v in probe['rows']:
        assert len(v['stats'])==3 and all(len(x)==13 for x in v['stats'])
        assert v['failures']==[sum(t['l2'] is None or t['l2']>.012 for t in series) for series in v['stats']]
        assert v['median']==[median(x['ms'] for x in group[1:]) for group in v['stats']]
    failures=sum(v['failures'][2] for v in probe['rows'])
    if mode=='before':
        assert failures>0 and not probe['calls'].get('attention/dense_gqa_metal')
    else:
        assert not failures and probe['calls']['attention/dense_gqa_metal']==156
        assert max(t['l2'] for v in probe['rows'] for t in v['stats'][2])<.004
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
    assert results['compare-'+mode]['calls']['attention/dense_gqa_metal']==60
    for which,n in [('decode',72),('prefill',20)]:
        r=results[which+'-'+mode]
        assert r['mode']==mode and r['device']=='mps' and r['fallback']=='0'
        assert len(r['rows'])==n
        for v in r['rows']:
            assert v['l2']<.004 and v['median']==list(map(median,v['warm']))
            if which=='prefill':
                assert v['exact_isolated']
        if which=='decode':
            assert r['calls']['flashinfer/split_decode']==120
    model=results['qwen-'+mode]
    assert model['device']=='mps' and model['mode']==mode and model['fallback']=='0'
    assert model['sha256']==base['sha256'] and model['dtype']=='torch.bfloat16'
    assert model['calls']['attention/dense_gqa_metal']==1536 and model['calls']['flashinfer/split_decode']==1536
    assert model['same_paged'] and len(model['stats'])==33
    ref=model['stats'][0]
    assert ref['path']=='oracle' and ref['finite'] and len(ref['tokens'])==8
    assert ref['tokens']==prior['results']['qwen-bfloat16-'+mode]['tokens'][0]
    times={}
    for path in ('native','masked','paged','dense'):
        group=[v for v in model['stats'] if v['path']==path]
        assert len(group)==8 and min(t['ms'] for t in group)>0
        if path!='native':
            for v in group:
                assert v['finite'] and v['repeat'] and v['tokens']==ref['tokens']
                assert v['errors'][0]<.02 and v['errors'][1]<.005
        times[path]=median(t['ms'] for t in group[1:])
    ratios[mode]=times['masked']/times['dense']
    print(mode,times)
report=dict(runtime=current,host=prior['host'],tests=466,wheel_tests=466,masked_to_dense=ratios,results=results)
(ROOT/'evidence/round117/results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
