import json
import re
from pathlib import Path
from statistics import median
from validation.round98.score import runtime

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round114'
prior=json.loads((ROOT/'evidence/round113/results.json').read_bytes())
assert prior['runtime']==runtime(ROOT/'.cache/round114/before')
current=runtime(ROOT)
assert current==runtime(ROOT/'.cache/round114/unpacked')
assert {k for k,v in current.items() if prior['runtime'].get(k)!=v}=={
    'infer_paged.py','infer_attention.py','segment_pack.metal','audit.py'}
for prefix in ('','wheel-'):
    assert re.search(r'Ran 455 tests .*\n\nOK\n',(OUT/(prefix+'tests.log')).read_text())
results={p.stem:json.loads(p.read_bytes()) for p in OUT.glob('*.json')}
assert results['before']==dict(no_packer=True,rejected=True)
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
    assert model['sha256']==base['sha256'] and model['inference_both'] and model['boolean_exact']
    assert model['calls']['flashinfer/paged_prefill_plan']==88 and model['calls']['flashinfer/paged_prefill_metal']==2112
    assert model['calls']['flashinfer/segment_packbits_metal']==48
    assert model['calls']['flashinfer/paged_bool_mask']==960 and model['calls']['flashinfer/paged_packed_mask']==1152
    assert model['median']==list(map(median,model['warm'])) and all(len(t)==4 for t in model['warm'])
    probe=results['probe-'+mode]
    assert probe['tokens']==model['native_tokens']==probe['oracle_tokens']
    assert probe['mode']==mode and probe['sha256']==base['sha256'] and probe['fallback']=='0'
    assert probe['calls']['flashinfer/paged_prefill_metal']==192
    assert len(probe['rows'])==192 and max(row['l2'][1] for row in probe['rows'])<.004
    assert sum(row['elements'] for row in probe['rows'])==559104
    # Record the failing native comparison explicitly. A successful pack
    # test does not count as a successful BF16 model equivalence test.
    assert len(model['errors'])==5
    assert model['tokens']==results['qwen-source']['tokens']
    mismatches=[(i,j) for i,(x,y) in enumerate(zip(model['native_tokens'],model['fixed_input_tokens']))
                for j,(a,b) in enumerate(zip(x,y)) if a!=b]
    assert mismatches==[(0,2)] and model['tokens'][1]==model['native_tokens'][1]
    assert model['tokens'][0]!=model['native_tokens'][0]
report=dict(prefill_sha256='9ad9a2c1a5cd3b5062040f497d282afd4ee0f4adcd5732fe07a80fe9c373b392',
            quantization_sha256='e0c0fcd9d45ce58fcdd8de4cc7b28d32cb7fcdfe47ef9fc6ff508cb7d738d18e',
            runtime=current,host=prior['host'],tests=455,wheel_tests=455,ratios=ratios,
            segmented_equivalent_to_boolean=True,bf16_qwen_native_equivalence=False,results=results)
(ROOT/'evidence/round114/results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
print(ratios,'BF16 native Qwen equivalence remains open')
