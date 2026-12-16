import json
import hashlib
import re
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round61'


def read(p):
    return json.loads(p.read_bytes())


def runtime(root):
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((root/'metalport').iterdir())
            if p.suffix in ('.py','.metal','.cu')}


def main():
    prev=read(ROOT/'evidence/round60/results.json')
    assert prev['runtime']==runtime(ROOT/'.cache/round61/before')
    assert re.search(r'Ran 274 tests .*\n\nOK\n',(OUT/'tests.log').read_text())
    report=dict(runtime=runtime(ROOT),host=prev['host'],tests=274,before=read(OUT/'before.json'))
    assert report['before']['rejected']==['Expected matching floating gate, up and down matrices']*2
    report['ranges']=read(Path(__file__).with_name('ranges.json'))
    report['order']=['unpartitioned_mps','mps_and_cpu_gloo']
    report['competitors']={}
    for adapter in ('mpsify','TorchDevice'):
        result=read(OUT/f'{adapter}.json')
        assert result==dict(adapter=adapter,stage='import',missing='triton')
        report['competitors'][adapter]=result
    from statistics import median
    for mode in ('source','dynamic'):
        report[mode]={}
        for prefix,key,count in [('', 'branches', 2), ('complete-', 'single_input_moe', 9)]:
            ranks=[read(OUT/f'{prefix}{mode}-{rank}.json') for rank in range(2)]
            for rank,r in enumerate(ranks):
                assert r['mode']==mode and r['rank']==rank and r['fallback']=='0'
                assert r['revision']=='e815299b0bcbac849fa540c768ef21845365c9eb'
                assert r['device']==('mps','cpu')[rank] and r['load_s']>0
                assert r['calls']['sharding/gloo_load']==count
                assert r['calls']['sharding/gloo_all_reduce']==6*count
                if count==2:
                    assert r['reject_mismatch']
                else:
                    assert r['backend']=='gloo' and r['calls']['sharding/block_fp8']==9
            root=ranks[0]
            assert root['calls']['e4m3.unpack/metal']==(15 if count==2 else 27)
            if count==2:
                assert root['router_matches']==2048 and root['partial_relative_l2']<1e-4
                measurements=root['results']
                assert [a['rows'] for a in measurements]==[256,13]
                assert all(a['unaligned']==[682,1365] for a in measurements)
            else:
                assert root['selected']==[48,196,0,198,75,80,197,46] and root['shape']==[1,7168]
                measurements=[root]
            for a in measurements:
                assert len(a['relative_l2'])==2 and max(a['relative_l2'])<1e-4
                assert len(a['warm_ms'])==2 and all(len(v)==5 and min(v)>0 for v in a['warm_ms'])
                assert a['median_ms']==[median(v) for v in a['warm_ms']]
            report[mode][key]=ranks
    (ROOT/'evidence/round61/results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
