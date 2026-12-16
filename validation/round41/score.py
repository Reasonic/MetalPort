"""Aggregate fresh-process medians only for validated masks and pinned inputs."""
from pathlib import Path
from statistics import median
import hashlib
import json
import re

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round41'
MODES=['native','source','dynamic','mpsify','TorchDevice']


def read(p):
    return json.loads(p.read_bytes())


def runtime(root):
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((root/'metalport').iterdir())
            if p.suffix in ('.py','.metal','.cu')}


def trial(name):
    r=read(OUT/('fixed-'+name+'.json'))
    assert len(r['ms'])==3 and r['median_ms']==median(r['ms'])
    assert r['fallback']=='0' and r['device']==('cpu' if name=='cpu' else 'mps')
    return r


def main():
    prev=read(ROOT/'evidence/round40/results.json')
    assert prev['runtime']==runtime(ROOT/'.cache/round41/before')
    assert re.search(r'Ran 230 tests .*\n\nOK\n',(OUT/'tests.log').read_text())
    report=dict(host=prev['host'],tests=230,runtime=runtime(ROOT),cpu=trial('cpu'),
        lock=read(Path(__file__).with_name('lock.json')),layout=read(OUT/'layout.json'),
        competitors=read(ROOT/'evidence/round15/competitors.json')['competitors'],accelerate_TorchDevice='1.11.0')
    assert len(report['layout'])==20 and all(r['q']<1e-4 for r in report['layout'])
    assert sum(r['native']>.01 for r in report['layout'])==6
    old=report['before']={m:trial(m+'-before') for m in MODES}
    for r in old.values():
        assert r['inputs']==report['cpu']['inputs'] and not r['accepted'] and r['changed_pixels']==47475
    for kind,modes in [('sdpa',['source','dynamic']),('eager',MODES)]:
        results=report[kind]={}
        for mode in modes:
            trials=[trial(f'{mode}-{kind}-{i}') for i in range(3)]
            for r in trials:
                assert r['mode']==mode and r['attention']==kind and r['inputs']==report['cpu']['inputs']
                assert r['accepted'] and r['changed_pixels']==0 and r['logit_error']<.001
                if kind=='sdpa':
                    assert r['calls']['attention/short_query_copy']>0
            ms=median(t['median_ms'] for t in trials)
            print(kind,mode,round(ms,3),[round(t['median_ms'],2) for t in trials])
            results[mode]=dict(ms=ms,trials=trials)
    for name in ('qwen','minilm'):
        item=report[name]=read(OUT/(name+'.json'))
        for mode in ('source','dynamic'):
            assert item[mode]['calls']['attention/short_query_copy']>0
            for r in item[mode]['rows']:
                assert r['relative_l2']<2e-5
                assert r['same_top1']==2*r['length'] if name=='qwen' else r['min_cosine']>.99999
    (ROOT/'evidence/round41/results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
