"""Verify the saved controls, model outputs and actual release tree before reporting."""
import hashlib
import json
from pathlib import Path
import re
import sys
from statistics import median

from validation.round98.score import runtime
from validation.round119.nvrtc import inputs,IMAGE,WHEEL
from validation.round119.triton_check import WHEELS

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round119'
prior=json.loads((ROOT/'evidence/round118/results.json').read_bytes())
saved=sys.argv[1:]==['--saved']
assert saved or not sys.argv[1:]
destination=ROOT/'evidence/round119/results.json'
if saved:
    archived=json.loads(destination.read_bytes())
else:
    assert prior['runtime']==runtime(ROOT/'.cache/round119/before')
current=runtime(ROOT)
if saved:
    assert current==archived['runtime']
else:
    assert current==runtime(ROOT/'.cache/round119/unpacked')
assert prior['runtime'].keys()<=current.keys()
assert {k for k,v in current.items() if prior['runtime'].get(k)!=v}=={
    'cuda_binding.py','cuda_launch.py','cuda_subset.py','cupy_plan.py','expert_parallel.py',
    'experts.py','infer_paged.metal','infer_paged.py','packed_linear.metal','packed_linear.py',
    'row_codegen.py','row_program.py','row_runtime.py','vector.py','vector_plan.py'}
if saved:
    results=archived['results']
else:
    for prefix in ('','wheel-'):
        assert re.search(r'Ran 496 tests .*\n\nOK\n',(OUT/(prefix+'tests.log')).read_text())
    results={p.stem:json.loads(p.read_bytes()) for p in OUT.glob('*.json')}
assert len(results)==46
triton=results['triton']
assert triton['version']=='3.5.1' and len(triton['compiler'])==4 and not triton['nvidia_execution']
assert triton['wheels']==WHEELS and triton['image']==IMAGE and len(triton['rows'])==4
for row in triton['rows']:
    binary=ROOT/f".cache/round119/ref-{row['shape'][1]}.bin"
    assert len(row['digest'])==64
    if not saved:
        assert hashlib.sha256(binary.read_bytes()).hexdigest()==row['digest']
for row in triton['compiler'].values():
    assert set(row)=={'ttir','ttgir','ptx','cubin'} and all(len(v)==64 for v in row.values())
nv=results['nvrtc']
assert nv['version']=='12.6' and not nv['executed'] and nv['wheel']==WHEEL and nv['image']==IMAGE
assert [(row['name'],row['arch'],row['source']) for row in nv['rows']]==[
    (name,arch,hashlib.sha256(src.encode()).hexdigest()) for name,src in inputs() for arch in (75,89,90)]
assert len(nv['rows'])==6 and all(len(row['ptx'])==64 for row in nv['rows'])
assert results['multi-before']['rejected']==2
base=json.loads((ROOT/'evidence/round52/results.json').read_bytes())['qwen-source']
liger=results['rows-before']
assert liger['review']==5 and liger['sha256']=='a55d52499d2496a87665bcbaf2faa573b61138c68066164395a96653639a52a6'
for competitor in ('mpsify','TorchDevice'):
    assert results['rows-'+competitor]==dict(missing='triton',sha256=liger['sha256'])
mixed=results['mixed']
assert mixed['current']['returncode']==0 and mixed['current']['calls']['attention/additive_mask']==1
assert mixed['before']['placed'] and mixed['before']['returncode'] in (-6,-11,0)
ratios={}
times={}
for mode in ('before','source','dynamic','mpsify','TorchDevice'):
    rep=results['compare-'+mode]
    new=mode in ('source','dynamic')
    assert rep['mode']==mode and rep['fallback']=='0' and rep['device']=='mps'
    times[mode]={r['digest']:r['median'] for r in rep['rows']}
    assert len(times[mode])==len(rep['rows'])==(12 if new else 10)
    for row in rep['rows']:
        assert row['median']==median(row['warm']) and len(row['warm'])==9
        assert row['passed'] and len(row['errors'])==10 and max(row['errors'])<.004
        assert min(row['warm'])>0 and row['first']>0
    if new:
        assert rep['calls']['attention/dense_gqa_metal']==120 and rep['calls']['attention/long_gqa']==100
for mode in ('source','dynamic'):
    common=times['before'].keys()
    assert common<times[mode].keys() and times['source'].keys()==times['dynamic'].keys()
    ratios[mode]={}
    for competitor in ('before','mpsify','TorchDevice'):
        assert common==times[competitor].keys()
        ratios[mode][competitor]=median(times[competitor][d]/times[mode][d] for d in common)
    for prefix in ('native-','native-wheel-'):
        native=results[prefix+mode]
        assert native['version']=='2.14.0' and native['mode']==mode and native['fallback']=='0'
        assert native['copies']==10 and native['exact'] and 0<native['both']<=native['pending']<=6
    for tag,n,count in [('staged',4,10),('multi',4,10),('rows',6,6),('interpreted',6,6),('pages',6,6)]:
        data=results[tag+'-'+mode]
        assert data['device']=='mps' and data['mode']==mode and data['fallback']=='0'
        assert len(data['rows'])==n
        for row in data['rows']:
            assert row['median']==[median(t[1:]) for t in row['times']]
            assert all(len(t)==count and min(t)>0 for t in row['times'])
            if n==4:
                assert row['exact'] and row['rejections']==4
                assert data['calls']['cuda_subset/multiple_outputs']==80
                assert data['calls']['cpp_extension/vector_result']==40
                assert data['calls'].get('cuda_subset/direct_offset',0)==(40 if tag=='multi' else 0)
            elif tag=='pages':
                assert row['exact_pair'] and max(row['worst'])<.004
                assert data['calls']['flashinfer/long_decode']==36 and data['calls']['attention/tiled_scratch']==24
            else:
                assert data['sha256']==liger['sha256'] and max(row['worst'])<1e-6
                assert data['calls']['triton.rows/program'+('_metal' if tag=='rows' else '')]==72
    for dev in ('cpu','mps'):
        ir=results[f'ir-{mode}-{dev}']
        assert ir['mode']==mode and ir['device']==dev and ir['fallback']=='0'
        assert [x['width'] for x in ir['rows']]==[x['shape'][1] for x in triton['rows']]
        assert all(x['padding'] and max(x['relative_l2'])<1e-6 for x in ir['rows'])
    q=results['qwen-'+mode]
    assert q['sha256']==base['sha256'] and q['mode']==mode and q['device']=='mps' and q['fallback']=='0'
    assert q['calls']['attention/transformers_grouped']==q['calls']['attention/dense_gqa_metal']==192
    ref=q['stats'][0]
    assert len(q['stats'])==17 and ref['path']=='oracle' and len(ref['tokens'])==8
    for row in q['stats']:
        assert row['ms']>0 and row['repeat'] and row['errors'][0]<.02 and row['errors'][1]<.005
        mismatch=[i for i,(a,b) in enumerate(zip(row['tokens'],ref['tokens'])) if a!=b]
        assert len(row['tokens'])==8 and mismatch==([1] if row['path']=='stock' else [])
    print(mode,ratios[mode],{p:median(x['ms'] for x in q['stats'][3:] if x['path']==p)
                             for p in ('stock','grouped')})
    bank=results['bank-'+mode]
    assert bank['mode']==mode and bank['fallback']=='0' and bank['calls']['fp8/packed_linear']==816
    for tag in ('v3','r1','r1_moe'):
        pair=bank[tag]
        assert pair['paired_l2']<1e-6
        for opt in ('packed','expanded'):
            row=pair[opt]
            assert row['peak']==8 and row['hits']>=72 and row['missing_rejected']
            assert row['ids']==pair['expanded']['ids'] and row['reads']==pair['expanded']['reads']
            assert row['output_l2']<1e-6 and row['weight_l2']<1e-6 and row['repeat_identical']
            assert row['median_ms']==median(row['repeat_ms']) and len(row['repeat_ms'])==9
        assert pair['packed']['expert_bytes']==352407552 and pair['expanded']['expert_bytes']==1409286144
    for rank in (0,2):
        d=results[f'disconnect-{mode}-{rank}']
        assert d['rank']==rank and d['owners']==3 and d['mode']==mode and d['fallback']=='0' and d['device']=='mps'
        assert d['poisoned'] and d['remote_exception_recovered'] and d['disconnected'] and 0<d['latency_s']<15
    ranks=[results[f'experts-{mode}-{i}'] for i in range(2)]
    for i,e in enumerate(ranks):
        p=results[f'pipeline-{mode}-{i}']
        for row in (e,p):
            assert row['rank']==i and row['device']=='mps' and row['physical_gpus']==1
            assert row['mode']==mode and row['fallback']=='0'
        assert not p['remote_launch'] and p['keys']==145 and p['source']==base['sha256']
        assert p['repeat'] and p['rejected']==3 and p['calls']['sharding/pipeline_step']==32
        assert p['median_ms']==median(p['times_ms'][1:]) and min(p['times_ms'])>0
        if not i:
            assert p['tokens']==base['generated']
    assert sum(e['calls']['sharding/expert_compute'] for e in ranks)==520
    assert ranks[0]['calls']['sharding/expert_transfer']==ranks[1]['calls']['sharding/expert_compute']
    for tag,total in (('v3',23),('r1',29)):
        for opt in ('expanded','packed'):
            left,right=[e[tag+'-'+opt] for e in ranks]
            assert left['rejected']==right['rejected']==5 and left['table_size']==right['table_size']==total
            a,b=[set(r['local_keys']) for r in (left,right)]
            assert a.isdisjoint(b) and len(a|b)==total and len(left['slots'])==26
            assert len({i for i,n in left['slots']})==23 and all(i in a|b and n>0 for i,n in left['slots'])
            assert left['cache_exact'] and left['routes_exact'] and left['repeat_exact']
            assert left['cpu_l2']<1e-6 and left['local_l2']<1e-6
            assert left['median_ms']==[median(left[t][1:]) for t in ('local_ms','split_ms')]
            size=left['owned_bytes']+right['owned_bytes']
            if opt=='expanded':
                assert size==left['local_bytes']
            else:
                assert .25<size/left['local_bytes']<.251
report=dict(runtime=current,host=prior['host'],tests=496,wheel_tests=496,
            median_attention_speedups=ratios,results=results)
if saved:
    assert archived==report
    print('Saved records and runtime digests verified')
else:
    destination.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
