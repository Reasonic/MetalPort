import json
import hashlib
import re
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round71'


def read(p):
    return json.loads(p.read_bytes())


def runtime(root):
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((root/'metalport').iterdir())
            if p.suffix in ('.py','.metal','.cu')}


def main():
    prev=read(ROOT/'evidence/round70/results.json')
    assert prev['runtime']==runtime(ROOT/'.cache/round71/before')
    assert re.search(r'Ran 311 tests .*\n\nOK\n',(OUT/'tests.log').read_text())
    report=dict(runtime=runtime(ROOT),host=prev['host'],tests=311,before=read(OUT/'before.json'))
    from statistics import median
    assert re.search(r'Ran 311 tests .*\n\nOK\n',(OUT/'wheel-tests.log').read_text())
    assert runtime(ROOT/'.cache/round71/unpacked')==report['runtime']
    report['wheel_tests']=311
    assert report['before']['review'] and report['before']['rejected']==['combine','transform']
    assert {k for k,v in report['runtime'].items() if prev['runtime'].get(k)!=v}=={
        'cuda_binding.py','vector.py','vector_plan.py','row_fusion.py'}
    for mode in ('source','dynamic'):
        r=read(OUT/(mode+'.json'))
        assert r['device']=='mps' and r['fallback']=='0' and r['mode']==mode
        assert r['loader_reviews']>0 and r['calls']['cpp_extension/dim3']==80
        assert r['calls']['cuda_subset/metal']==r['calls']['triton.pointwise/metal']==80
        assert len(r['rows'])==len({(t['name'],t['elements']) for t in r['rows']})==16
        assert sum(t['wan'] for t in r['rows'])==4
        for row in r['rows']:
            assert row['max_abs']<=1e-6 and len(row['first_ms'])==len(row['warm_ms'])
            assert len(row['warm_ms'])==(3 if row['name'] in ('series','refine') else 2)
            assert min(row['first_ms'])>0 and all(len(s)==9 and min(s)>0 for s in row['warm_ms'])
            assert row['median_ms']==list(map(median,row['warm_ms']))
        report[mode]=r
    for mode in ('mpsify','TorchDevice'):
        r=read(OUT/(mode+'.json'))
        assert r==dict(stage='Triton import',missing='triton')
        report[mode]=r
    report['wan']={}
    for label in ('384x640x17x40-5-3.5-dynamic','384x640x17x40-5-3.5-dynamic-mps'):
        f=ROOT/'outputs/round70'/label
        info=read(Path(str(f)+'.json'))
        assert info['sha256']==hashlib.sha256(Path(str(f)+'.npy').read_bytes()).hexdigest()
        assert info['device']=='mps' and info['seconds']>0
        if label.endswith('dynamic'):
            assert info['fallback']=='0' and info['calls']['tensor.cuda']==2 and info['calls']['to']==2
            assert len(info['sampled_driver_bytes'])==len(info['latent_stats'])==40
            assert info['shape']==[1,48,5,24,40]
        else:
            assert info['tiled'] and info['shape']==[1,17,3,384,640]
            review=read(ROOT/'validation/round71/review.json')
            if review['sha256']==info['sha256']:
                info['review']=review
        report['wan'][label]=info
    (ROOT/'evidence/round71/results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
