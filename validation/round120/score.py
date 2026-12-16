"""Audit the seven local extensions. No checkpoint data is included in the report."""
import hashlib
import json
from pathlib import Path
import re
from statistics import median
import sys

from validation.round98.score import runtime
from validation.round120.nvrtc import inputs, IMAGE, WHEEL
from validation.round120.triton_check import WHEELS

ROOT=Path(__file__).resolve().parents[2]
HERE=ROOT/'validation/round120'
OUT=ROOT/'outputs/round120'
destination=ROOT/'evidence/round120/results.json'
prior=json.loads((ROOT/'evidence/round119/results.json').read_bytes())
current=runtime(ROOT)
saved=sys.argv[1:]==['--saved']
assert saved or not sys.argv[1:]
assert prior['runtime'].keys()<=current.keys()
assert {k for k,v in current.items() if prior['runtime'].get(k)!=v}=={
    'collectives.py','experts.py','cuda_binding.py','cuda_helpers.py','cuda_subset.py','cupy_plan.py',
    'infer_paged.metal','infer_paged.py','query_tile.metal','row_codegen.py','row_program.py',
    'row_runtime.py','sdpa_layout.py'}
if saved:
    archived=json.loads(destination.read_bytes())
    r=archived['results']
else:
    assert runtime(ROOT/'.cache/round120/before')==prior['runtime']
    assert current==runtime(ROOT/'.cache/round120/unpacked')
    for prefix in ('','wheel-'):
        assert re.search(r'Ran 506 tests .*\n\nOK\n',(OUT/(prefix+'tests.log')).read_text())
    r={p.stem:json.loads(p.read_bytes()) for p in OUT.glob('*.json') if not p.stem.startswith('initial-')}
assert len(r)==29
assert r['helpers-before']['rejected'] and r['norm-before-cpu']['review']
assert r['layouts-before']['rows']==[dict(skipped=True)]*32
nv=r['nvrtc']
assert nv['version']=='12.6' and not nv['executed'] and nv['wheel']==WHEEL and nv['image']==IMAGE
assert [(t['name'],t['arch'],t['source']) for t in nv['rows']]==[
    (name,arch,hashlib.sha256(s.encode()).hexdigest()) for name,s in inputs() for arch in (75,89,90)]
assert len(nv['rows'])==6 and all(len(t['ptx'])==64 for t in nv['rows'])
tr=r['triton']
assert tr['version']=='3.5.1' and set(tr['compiler'])=={'fp16','bf16','fp32'}
assert tr['source']==hashlib.sha256((HERE/'callers/norm120.py').read_bytes()).hexdigest()
assert tr['wheels']==WHEELS and tr['image']==IMAGE and not tr['nvidia_execution']
assert len(tr['rows'])==4
for row in tr['compiler'].values():
    assert set(row)=={'ttir','ttgir','ptx','cubin'} and all(len(v)==64 for v in row.values())
if not saved:
    for row in tr['rows']:
        data=ROOT/f".cache/round120/ref-{row['shape'][1]}.bin"
        assert hashlib.sha256(data.read_bytes()).hexdigest()==row['digest']


def timing(row,n,paths=0):
    if paths:
        assert len(row['times'])==paths and all(len(t)==n and min(t)>0 for t in row['times'])
        assert row['median']==[median(t[1:]) for t in row['times']]
    else:
        assert len(row['times'])==n and min(row['times'])>0
        assert row['median']==median(row['times'][1:])


summary={}
for mode in ('source','dynamic'):
    def read(key,suffix=''):
        data=r[key+'-'+mode+suffix]
        assert data['mode']==mode and data['fallback']=='0'
        return data
    for prefix in ('native','native-wheel'):
        native=read(prefix)
        assert native['version']=='2.14.0' and native['copies']==10 and native['exact']
        assert 0<native['both']<=native['pending']<=6
    for rank in (0,2):
        lost=read('drop',f'-{rank}')
        assert lost['rank']==rank and lost['device']=='mps' and lost['rejected']==6
        assert all(lost[k] for k in ('recovered','no_reuse','restored','untouched')) and 0<lost['latency']<12
    workers=[read('deep',f'-{i}') for i in range(2)]
    for i,w in enumerate(workers):
        assert w['model']=='fdb7995bc234badbf0011b5af8cf391be94343abc51305428cb9a04452116f02'
        assert w['rank']==i and w['physical_gpus']==1 and w['device']=='mps' and w['rejected']==5
        assert w['calls']['gloo/staged_sum']==603 and w['calls']['gloo/staged_gather']==32
        model=w['micro']
        assert model['full_parameters']==3875584 and model['weights']==2016000 and model['synthetic']
        assert model['logits_l2']<2e-6 and len(model['cache_l2'])==8 and max(model['cache_l2'])<2e-6
        assert model['identical'] and model['tokens']==r['deep-source-0']['micro']['tokens']
        assert list(map(len,model['tokens']))==[8,8]
        assert model['seen']==[[k,j] for k in range(3) for j in range(i*4,i*4+4)]
        timing(model,4)
        for case in ('v3','r1'):
            layer=w[case]
            timing(layer,6)
            assert layer['routes_exact'] and layer['repeat_exact'] and layer['output_l2']<1e-6
            assert layer['local_heads']==64 and all(k==-1 or k//128==i for k in layer['reads'])
            expanded=w[case+'-expanded']
            packed=w[case+'-packed']
            assert packed['reads']==expanded['reads']
            assert .25<packed['expert_bytes']/expanded['expert_bytes']<.251
            assert expanded['paired_l2']==0 and packed['paired_l2']<1e-6
            for row in (packed,expanded):
                timing(row,6)
                assert row['routes_exact'] and row['repeat_exact'] and row['output_l2']<1e-6
                assert row['local_heads']==64 and all(k==-1 or k//128==i for k in row['reads'])
    for case,total in (('v3',23),('r1',29),('v3-packed',23),('r1-packed',23)):
        left,right=[set(w[case]['reads']) for w in workers]
        assert left&right=={-1} and len(left|right)==total
    cuda=read('helpers')
    assert cuda['calls']['cpp_extension/generated']==40 and cuda['calls']['cuda_subset/metal']==120
    assert cuda['calls']['cuda_subset/direct_offset']==120 and len(cuda['rows'])==5
    for row in cuda['rows']:
        timing(row,8,4)
        assert row['exact'] and max(row['worst'])<2e-6
    for dev in ('cpu','mps'):
        norm=read('norm','-'+dev)
        assert norm['device']==dev and len(norm['rows'])==30
        assert norm['calls']['triton.rows/program'+('_metal' if dev=='mps' else '')]==180
        assert [x['interpreter'] for x in norm['rows'] if x['interpreter'] is not None]==[0.]*4
        for row in norm['rows']:
            timing(row,6)
            assert row['padding'] and row['error']<{'torch.float16':.0005,'torch.float32':1e-6,
                                                  'torch.bfloat16':.004}[row['types'][-1]]
    layouts=read('layouts')
    assert layouts['calls']['attention/asymmetric_width']==192 and layouts['calls']['attention/mixed_layout']==96
    assert len(layouts['rows'])==32
    for row in layouts['rows']:
        timing(row,6)
        assert row['layouts_exact'] and row['relative_l2']<.004
    tiles=read('tiles')
    assert len(tiles['rows'])==48 and tiles['calls']['attention/query_tile']==336
    assert tiles['calls']['attention/tiled_scratch']==28
    keep=[]
    excluded=[]
    for row in tiles['rows']:
        timing(row,7,2)
        assert row['exact']
        group=excluded if row['m']==2 and row['mask'] else keep
        group.append(row['median'][0]/row['median'][1])
    assert len(keep)==40 and len(excluded)==8
    mla=read('mla')
    assert len(mla['rows'])==4 and mla['calls']['attention/query_tile']==32
    for row in mla['rows']:
        timing(row,8,3)
        assert row['exact'] and row['errors'][1]==row['errors'][2] and row['errors'][1]<.004
    summary[mode]=dict(chosen=median(keep),wins=sum(v>1 for v in keep),masked_two=median(excluded),
                       projected=median(t['median'][2]/t['median'][1] for t in mla['rows']))
    print(mode,summary[mode])
report=dict(runtime=current,host=prior['host'],tests=506,wheel_tests=506,results=r,tile_ratios=summary)
if saved:
    assert report==archived
else:
    destination.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
