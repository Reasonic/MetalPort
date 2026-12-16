import json
import hashlib
import re
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round87'


def read(p):
    return json.loads(p.read_bytes())


def runtime(root):
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((root/'metalport').iterdir())
            if p.suffix in ('.py','.metal','.cu')}


def main():
    prev=read(ROOT/'evidence/round86/results.json')
    assert prev['runtime']==runtime(ROOT/'.cache/round87/before')
    assert re.search(r'Ran 340 tests .*\n\nOK\n',(OUT/'tests.log').read_text())
    report=dict(runtime=runtime(ROOT),host=prev['host'],tests=340,before=read(OUT/'before.json'))
    from statistics import median
    assert re.search(r'Ran 340 tests .*\n\nOK\n',(OUT/'wheel-tests.log').read_text())
    assert runtime(ROOT/'.cache/round87/unpacked')==report['runtime']
    report['wheel_tests']=340
    assert {k for k,v in report['runtime'].items() if prev['runtime'].get(k)!=v}=={'gguf_blocks.py'}
    assert report['before']['route']=='stock'
    report['mapping']=read(OUT/'mapping.json')
    report['manifest']=read(OUT/'manifest.json')
    meta=report['mapping']
    assert meta['mapped']==1801 and meta['packed']==1361 and len(meta['checks'])==4
    for row in meta['checks'].values():
        assert row['relative_error']<.002 and row.get('without_swap',1)>.1
    keys=set(report['manifest']['samples'])
    assert len(keys)==32
    for mode in ('source','dynamic','native','mpsify','TorchDevice'):
        r=read(OUT/(mode+'.json'))
        assert r['mode']==mode and r['device']=='mps' and r['fallback']=='0'
        assert len(r['cases'])==3
        if mode in ('source','dynamic'):
            assert r['calls']=={'gguf/Q4_K':48,'gguf/Q5_K':12,'tensor.cuda':144}
            assert len(r['gguf_files'])==24 and r['version']=='0.37.1'
            assert {key for x in r['gguf_files'] for key in x['targets']}==keys
            assert max(e for x in r['gguf_files'] for e in x['relative_errors'])<.1
            assert max(e for x in r['cases'] for e in x['vs_cpu_fp32'])<.001
            times=[x['warm_ms'][1] for x in r['gguf_files'] if x['warm_ms']]
            forwards=[x['warm_ms'][1] for x in r['cases']]
        else:
            times=[x['warm_ms'] for x in r['matrices']]
            forwards=[x['warm_ms'] for x in r['cases']]
        assert len(times)==10 and all(len(t)==5 and min(t)>0 for t in times)
        assert all(len(t)==7 and min(t)>0 for t in forwards)
        r['unpack_sum_medians_ms']=sum(map(median,times))
        r['forward_medians_ms']=list(map(median,forwards))
        report[mode]=r
        assert [(x['grid'],x['sha256']) for x in r['cases']]==[(x['grid'],x['sha256']) for x in report['source']['cases']]
    assert [x['sha256'] for x in report['source']['gguf_files']]==[x['sha256'] for x in report['dynamic']['gguf_files']]
    (ROOT/'evidence/round87/results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
