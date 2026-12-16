import json
import hashlib
import re
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round75'


def read(p):
    return json.loads(p.read_bytes())


def runtime(root):
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((root/'metalport').iterdir())
            if p.suffix in ('.py','.metal','.cu')}


def main():
    prev=read(ROOT/'evidence/round74/results.json')
    assert prev['runtime']==runtime(ROOT/'.cache/round75/before')
    assert re.search(r'Ran 318 tests .*\n\nOK\n',(OUT/'tests.log').read_text())
    report=dict(runtime=runtime(ROOT),host=prev['host'],tests=318,before=read(OUT/'before.json'))
    from statistics import median
    assert re.search(r'Ran 318 tests .*\n\nOK\n',(OUT/'wheel-tests.log').read_text())
    assert runtime(ROOT/'.cache/round75/unpacked')==report['runtime']
    report['wheel_tests']=318
    assert {k for k,v in report['runtime'].items() if prev['runtime'].get(k)!=v}=={
        'paged_ops.py','paged_ops.metal','placement.py','compat.py'}
    base=read(ROOT/'evidence/round52/results.json')['qwen-source']
    digest=report['before']['sha256']
    for mode in ('before','mpsify','TorchDevice'):
        report[mode]=read(OUT/(mode+'.json'))
        assert report[mode]==dict(absent=['paged_attention_v2'],sha256=digest)
    for mode in ('source','dynamic'):
        for prefix in ('','staged-','split-','generate-','initial-','single-'):
            key=prefix+mode
            r=read(OUT/(key+'.json'))
            assert r['sha256']==digest and r['mode']==mode and r['device']=='mps' and r['fallback']=='0'
            if 'rows' in r:
                assert len(r['rows'])==18 and r['calls']['paged_cache/attention_v2']==108
                assert r['calls'].get('paged_cache/partition_metal',0)==(0 if prefix=='staged-' else 108)
                for row in r['rows']:
                    assert row['cache_exact'] and row['scratch_checked']
                    assert row['median_ms']==list(map(median,row['warm_ms']))
                    assert all(len(t)==5 and min(t)>0 for t in row['warm_ms'])
                    assert max(row['relative_l2'])<{'torch.float32':1e-5,'torch.float16':.002,
                                                   'torch.bfloat16':.013}[row['dtype']]
            else:
                assert r['tokens']==base['generated'] and r['weights']==base['sha256']
                assert r['calls']['paged_cache/attention_v2']==49 and max(r['relative_l2'])<1e-4
                assert r['calls'].get('paged_cache/single_partition',0)==(0 if prefix=='initial-' else 49)
                assert r['median_ms']==list(map(median,r['warm_ms']))
                assert all(len(t)==6 and min(t)>0 for t in r['warm_ms'])
            report[key]=r
    review=read(Path(__file__).with_name('review.json'))
    assert len(review)==3
    for tag,verified in review.items():
        r=read(OUT/(tag+'.json'))
        assert r['sha256']==verified['sha256']==hashlib.sha256((OUT/(tag+'.png')).read_bytes()).hexdigest()
        assert r['latent']==read(ROOT/'outputs/round70'/(tag+'.json'))
        assert verified['result']=='fail' and r['latent']['steps']==20
        report[tag]=r
    for name in ('stable','isolated'):
        log=(OUT/(name+'.log')).read_text()
        measured=[float(t) for t in re.findall('measured ([0-9.]+)',log)]
        assert len(measured)==6 and min(measured)>0 and 'repeat 0' in log
        status='timeout' if 'timeout' in log else 'order error' if 'not recorded after start' in log else 'returned'
        report[name]=dict(version=log.splitlines()[0],ms=measured,empty_pair_repeat=status)
    (ROOT/'evidence/round75/results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
