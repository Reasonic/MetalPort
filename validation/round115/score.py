import json
import re
from pathlib import Path
from statistics import median
from validation.round98.score import runtime

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round115'
prior=json.loads((ROOT/'evidence/round114/results.json').read_bytes())
assert prior['runtime']==runtime(ROOT/'.cache/round115/before')
current=runtime(ROOT)
assert current==runtime(ROOT/'.cache/round115/unpacked')
assert {k for k,v in current.items() if prior['runtime'].get(k)!=v}=={
    'infer_paged.py','infer_paged.metal'}
for prefix in ('','wheel-'):
    assert re.search(r'Ran 458 tests .*\n\nOK\n',(OUT/(prefix+'tests.log')).read_text())
results={p.stem:json.loads(p.read_bytes()) for p in OUT.glob('*.json')}
assert prior['bf16_qwen_native_equivalence'] is False
assert not (set(results)-{'mpsify','TorchDevice','source','dynamic'}-{
    stem+'-'+mode for mode in ('source','dynamic')
    for stem in ('native','native-wheel','compare','probe-original','probe-story','probe-facts',
                 'qwen-original','qwen-story','qwen-facts')})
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
    assert r['calls']['flashinfer/segment_packbits_metal']==30
    assert r['calls']['flashinfer/paged_prefill_plan']==80 and r['calls']['flashinfer/paged_prefill_metal']==160
    assert r['calls']['flashinfer/paged_bool_mask']==60 and r['calls']['flashinfer/paged_packed_mask']==100
    rows=r['rows']
    assert len(rows)==20 and len({(x['layout'],x['packed'],tuple(x['lengths'])) for x in rows})==20
    assert sum(len(x['counts']) for x in rows)==60
    for v in rows:
        assert v['exact_isolated'] and v['l2']<.004 and v['plan_ms']>0
        assert v['median']==list(map(median,v['warm'])) and all(min(t)>0 and len(t)==4 for t in v['warm'])
        assert all(min(t)>0 and len(t)==6 for t in v['packing'])
        offsets=[0]
        for q,k in zip(v['counts'],v['lengths']):
            offsets.append(offsets[-1]+(q*k+7)//8)
        assert offsets==v['offsets']
    ratios[mode]=median(v['median'][0]/v['median'][1] for v in rows)
    compare=results['compare-'+mode]
    assert compare['mode']==mode and compare['fallback']=='0' and compare['device']=='mps'
    assert compare['calls']['flashinfer/batch_decode_metal']==200
    assert not any(k.startswith('attention/') for k in compare['calls'])
    assert len(compare['rows'])==10
    for v in compare['rows']:
        assert v['relative'][2]<.004 and v['median']==list(map(median,v['warm']))
        assert len(v['warm'])==3 and all(len(t)==9 and min(t)>0 for t in v['warm'])
        if v['offset']:
            assert v['relative'][2]<v['relative'][1]*.05
    for name in ('original','story','facts'):
        model=results['qwen-'+name+'-'+mode]
        assert (model['mode'],model['device'],model['fallback'])==(mode,'mps','0')
        assert model['sha256']==base['sha256'] and model['inference_both'] and model['boolean_exact']
        assert model['calls']['flashinfer/paged_prefill_plan']==88 and model['calls']['flashinfer/paged_prefill_metal']==2112
        assert model['calls']['flashinfer/segment_packbits_metal']==48
        assert model['calls']['flashinfer/paged_bool_mask']==960 and model['calls']['flashinfer/paged_packed_mask']==1152
        assert model['median']==list(map(median,model['warm'])) and all(len(t)==4 for t in model['warm'])
        probe=results['probe-'+name+'-'+mode]
        assert probe['tokens']==model['native_tokens']==probe['oracle_tokens']
        assert probe['mode']==mode and probe['sha256']==base['sha256'] and probe['fallback']=='0'
        assert probe['calls']['flashinfer/paged_prefill_metal']==192
        assert len(probe['rows'])==192 and max(row['l2'][1] for row in probe['rows'])<.004
        assert sum(row['elements'] for row in probe['rows'])==2*(len(model['prompts'][0])+7)*24*896
        assert model['tokens']==model['native_tokens']==model['fixed_input_tokens']
        assert len(model['tokens'])==2 and all(len(t)==8 for t in model['tokens'])
        assert model['tokens']==results['qwen-'+name+'-source']['tokens']
        assert len(model['errors'])==5 and all(a<.03 and b<.006 for a,b in model['errors'])
        if name=='original':
            old=prior['results']['probe-'+mode]
            assert old['tokens']==probe['tokens'] and old['rows'][0]['rounded_misses'][1]==30
            assert probe['rows'][0]['rounded_misses'][1]==0
            assert sum(r['rounded_misses'][1] for r in probe['rows'])<sum(r['rounded_misses'][1] for r in old['rows'])
        print(mode,name,model['median'],sum(r['rounded_misses'][1] for r in probe['rows']))
report=dict(runtime=current,host=prior['host'],tests=458,wheel_tests=458,ratios=ratios,
            greedy_matches_per_mode=48,results=results)
(ROOT/'evidence/round115/results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
