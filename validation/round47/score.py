import json
import hashlib
import re
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round47'


def read(p):
    return json.loads(p.read_bytes())


def runtime(root):
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((root/'metalport').iterdir())
            if p.suffix in ('.py','.metal','.cu')}


def main():
    prev=read(ROOT/'evidence/round46/results.json')
    assert prev['runtime']==runtime(ROOT/'.cache/round47/before')
    assert re.search(r'Ran 249 tests .*\n\nOK\n',(OUT/'tests.log').read_text())
    report=dict(runtime=runtime(ROOT),host=prev['host'],tests=249,before=read(OUT/'before.json'))
    assert len(report['before']['rows'])==3 and all(r['rejected'] for r in report['before']['rows'])
    report['nodes']={}
    report['grid_runtime']=runtime(ROOT/'.cache/round47/grid')
    assert {k for k,v in report['runtime'].items() if report['grid_runtime'].get(k)!=v}=={'compat.py','placement.py'}
    report['sources']=read(ROOT/'validation/round47/lock.json')
    pins=read(ROOT/'evidence/round15/competitors.json')
    for mode in ('source','dynamic'):
        trial=read(OUT/(mode+'.json'))
        assert trial['mode']==mode and trial['fallback']=='0' and trial['device']=='mps'
        assert len(trial['rows'])==15 and len(trial['load_ms'])==3
        assert trial['calls']['cpp_extension/generated']==trial['calls']['cuda_subset/metal']==135
        for row in trial['rows']:
            assert row['tree_exact'] and len(row['ms'])==len(row['first_ms'])==2
            assert all(len(t)==8 and min(t)>0 for t in row['ms'])
            block=256 if row['name']=='partial' else 128
            assert row['groups']==(row['n']-1)//block+1
        report[mode]=trial
    for mode in ('cpu','mapped','native','mpsify','TorchDevice','before','grid-source','grid-dynamic','source','dynamic'):
        name=mode if mode.startswith('grid-') else 'nodes-'+mode
        r=read(OUT/(name+'.json'))
        assert r['mode']==mode.removeprefix('grid-') and r['fallback']=='0'
        assert r['device']==('cpu' if mode=='cpu' else 'mps')
        assert set(r['nodes'])=={'ifrnet','amt'}
        if mode in ('mpsify','TorchDevice'):
            r['revision']=pins['competitors'][mode]
        if mode in ('source','dynamic','grid-source','grid-dynamic'):
            assert r['calls']['grid_forward/metal']==400 and r['calls']['load']==8
            assert r['calls'].get('load/cpu_copy',0)==(0 if mode.startswith('grid-') else 8)
        for model,item in r['nodes'].items():
            if mode in ('native','mpsify','TorchDevice'):
                assert item['error']
            elif mode=='before' and model=='amt':
                assert item['rmse_cpu']>1.e-3
            else:
                assert item['device']==r['device'] and item['shape']==[3,144,256,3]
                assert item['rmse_cpu']<1.e-4 and item['max_abs_cpu']<1.e-3
                assert mode=='cpu' or item['max_abs_mapped']<1.e-3
                assert len(item['full_ms'])==3 and len(item['resident_ms'])==5
                assert min(item['full_ms']+item['resident_ms']+[item['first_node_ms']])>0
        report['nodes'][mode]=r
    for model in ('ifrnet','amt'):
        for metric in ('max_abs_cpu','rmse_cpu','max_abs_mapped'):
            assert report['nodes']['source']['nodes'][model][metric]==report['nodes']['dynamic']['nodes'][model][metric]
    (ROOT/'evidence/round47/results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
