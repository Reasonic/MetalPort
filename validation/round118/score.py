"""Gate the seven local extensions without declaring the parent milestones complete."""
from pathlib import Path
from statistics import median
import hashlib
import json
import re

from validation.round98.score import runtime
from validation.round118.nvrtc import inputs, IMAGE, WHEEL
from validation.round118.triton_check import WHEELS

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round118'
prior=json.loads((ROOT/'evidence/round117/results.json').read_bytes())
assert prior['runtime']==runtime(ROOT/'.cache/round118/before')
current=runtime(ROOT)
assert current==runtime(ROOT/'.cache/round118/unpacked')
assert set(prior['runtime'])<=current.keys()
assert {k for k,v in current.items() if prior['runtime'].get(k)!=v}=={
    'cuda_subset.py','cuda_binding.py','cupy_plan.py','vector.py','vector_plan.py',
    'infer_paged.py','infer_paged.metal','sdpa_layout.py','hf_attention.py',
    'sharding.py','expert_parallel.py','strided_plan.py'}
for prefix in ('','wheel-'):
    assert re.search(r'Ran 481 tests .*\n\nOK\n',(OUT/(prefix+'tests.log')).read_text())
results={p.stem:json.loads(p.read_bytes()) for p in OUT.glob('*.json') if not p.name.startswith('external-')}
assert len(results)==35
triton=results['triton']
assert triton['version']=='3.5.1' and set(triton['compiler'])=={'75','89'} and not triton['nvidia_execution']
assert triton['source']==hashlib.sha256((Path(__file__).parent/'callers/tiles118.py').read_bytes()).hexdigest()
assert triton['wheels']==WHEELS and triton['image']==IMAGE
for row in triton['compiler'].values():
    assert set(row)=={'ttir','ttgir','ptx','cubin'} and all(len(v)==64 for v in row.values())
nv=results['nvrtc']
assert nv['version']=='12.6' and not nv['executed'] and nv['wheel']==WHEEL and nv['image']==IMAGE
assert len(nv['rows'])==54
assert [(row['name'],row['arch'],row['source']) for row in nv['rows']]==[
    (name,arch,hashlib.sha256(src.encode()).hexdigest()) for name,src in inputs() for arch in (75,89,90)]
assert all(len(row['ptx'])==64 for row in nv['rows'])
assert results['kernels-before']['rejected']==['while','fixed_grid','tiled']
base=json.loads((ROOT/'evidence/round52/results.json').read_bytes())['qwen-source']
liger=results['liger-before']
assert liger['review'] and liger['sha256']=='9b05bcc5682de13d4a593bccf18809c9298f4493de8358ba21aaa436592c7356'
assert all(results['liger-'+name]==dict(missing='triton') for name in ('mpsify','TorchDevice'))
ratios={}
for mode in ('before','source','dynamic','mpsify','TorchDevice'):
    rep=results['compare-'+mode]
    assert rep['mode']==mode and rep['fallback']=='0' and rep['device']=='mps' and len(rep['rows'])==8
    for r,ref in zip(rep['rows'],results['compare-source']['rows']):
        assert r['digest']==ref['digest'] and r['median']==median(r['warm'])
        assert len(r['warm'])==9 and min(r['warm'])>0 and r['first']>0
        assert r['passed'] and len(r['errors'])==10 and max(r['errors'])<.012
        if mode in ('source','dynamic'):
            assert max(r['errors'])<.004 and rep['calls']['attention/dense_gqa_metal']==80
for mode in ('source','dynamic'):
    raw=results['raw-'+mode]
    assert raw['mode']==mode and raw['device']=='mps' and raw['fallback']=='0'
    assert raw['source']==nv['rows'][0]['source'] and len(raw['rows'])==5
    assert raw['calls']['cupy/compile_metal']==1 and raw['calls']['cupy/current_stream']==30
    assert raw['calls']['cuda_subset/grid_stride']==30 and raw['calls']['cuda_subset/metal']==30
    for row,ref in zip(raw['rows'],results['raw-source']['rows']):
        assert all(row[k]==ref[k] for k in ('n','g','b','inputs','output'))
        assert len(row['times'])==6 and min(row['times'])>0 and row['median']==median(row['times'][1:])
    update=results['liger-'+mode]
    assert update['mode']==mode and update['device']=='mps' and update['fallback']=='0'
    assert update['sha256']==liger['sha256'] and update['calls']['triton.rows/strided']==72
    assert len(update['rows'])==12
    for row in update['rows']:
        assert row['exact'] and len(row['times'])==6 and min(row['times'])>0
        assert row['median']==median(row['times'][1:])
    ratios[mode]={}
    for competitor in ('before','mpsify','TorchDevice'):
        ratios[mode][competitor]=median(x['median']/y['median'] for x,y in zip(
            results['compare-'+competitor]['rows'],results['compare-'+mode]['rows']))
    for prefix in ('native-','native-wheel-'):
        native=results[prefix+mode]
        assert native['version']=='2.14.0' and native['mode']==mode and native['fallback']=='0'
        assert native['copies']==10 and native['exact'] and 0<native['both']<=native['pending']<=6
    k=results['kernels-'+mode]
    assert k['mode']==mode and k['device']=='mps' and k['fallback']=='0'
    assert k['interpreter']==triton['rows'] and len(k['rows'])==4
    assert k['calls']['cuda_subset/grid_stride']==80 and k['calls']['cpp_extension/generated']==40
    assert k['calls']['triton.rows/loop']==44 and k['calls']['cuda_subset/metal']==80
    for r in k['rows']:
        assert r['padding_exact'] and max(r['worst_l2'])<1e-6
        assert all(len(t)==10 and min(t)>0 for t in r['times_ms'])
        assert [median(t[1:]) for t in r['times_ms']]==r['median_ms']
    q=results['qwen-'+mode]
    assert q['sha256']==base['sha256'] and q['mode']==mode and q['device']=='mps' and q['fallback']=='0'
    assert q['calls']['attention/transformers_grouped']==q['calls']['attention/dense_gqa_metal']==192
    ref=q['stats'][0]
    assert len(q['stats'])==17 and ref['path']=='oracle' and len(ref['tokens'])==8
    for r in q['stats']:
        assert r['tokens']==ref['tokens'] and r['repeat'] and r['ms']>0
        assert r['errors'][0]<.02 and r['errors'][1]<.005
    print(mode,ratios[mode],{p:median(x['ms'] for x in q['stats'][3:] if x['path']==p)
                             for p in ('stock','grouped')})
    for rank in (0,2):
        d=results[f'disconnect-{mode}-{rank}']
        assert d['rank']==rank and d['owners']==3 and d['mode']==mode and d['fallback']=='0'
        assert d['poisoned'] and d['remote_exception_recovered'] and d['disconnected'] and 0<d['latency_s']<15
    ranks=[results[f'experts-{mode}-{i}'] for i in range(2)]
    for i,e in enumerate(ranks):
        p=results[f'local-{mode}-{i}']
        for row in (e,p):
            assert row['rank']==i and row['device']==('cpu' if i else 'mps')
            assert row['mode']==mode and row['fallback']=='0'
        assert not p['remote_launch'] and p['keys']==145 and p['source']==base['sha256']
        assert p['repeat'] and p['rejected']==3 and p['calls']['sharding/pipeline_step']==32
        assert p['median_ms']==median(p['times_ms'][1:]) and min(p['times_ms'])>0
        if not i:
            assert p['tokens']==base['generated']
            print('pipeline',p['median_ms'])
        assert e['calls']['sharding/expert_load']==sum(len(e[tag]['local_keys']) for tag in ('v3','r1'))
    assert sum(e['calls']['sharding/expert_compute'] for e in ranks)==260
    assert ranks[0]['calls']['sharding/expert_transfer']==ranks[1]['calls']['sharding/expert_compute']
    for tag,total in (('v3',23),('r1',29)):
        left,right=[e[tag] for e in ranks]
        assert left['rejected']==right['rejected']==5 and left['table_size']==right['table_size']==total
        a,b=[set(r['local_keys']) for r in (left,right)]
        assert a.isdisjoint(b) and len(a|b)==total and len(left['slots'])==26
        assert len({i for i,n in left['slots']})==23 and all(i in a|b and n>0 for i,n in left['slots'])
        assert left['cache_exact'] and left['routes_exact'] and left['repeat_exact']
        assert left['cpu_l2']<1e-6 and left['local_l2']<1e-6
        assert left['median_ms']==[median(left[t][1:]) for t in ('local_ms','split_ms')]
report=dict(runtime=current,host=prior['host'],tests=481,wheel_tests=481,
            median_attention_speedups=ratios,results=results)
(ROOT/'evidence/round118/results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
