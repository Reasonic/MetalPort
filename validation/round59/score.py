import json
import hashlib
import re
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round59'


def read(p):
    return json.loads(p.read_bytes())


def runtime(root):
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((root/'metalport').iterdir())
            if p.suffix in ('.py','.metal','.cu')}


def main():
    prev=read(ROOT/'evidence/round58/results.json')
    assert prev['runtime']==runtime(ROOT/'.cache/round59/before')
    assert re.search(r'Ran 271 tests .*\n\nOK\n',(OUT/'tests.log').read_text())
    report=dict(runtime=runtime(ROOT),host=prev['host'],tests=271,before=read(OUT/'before.json'))
    assert report['before']['sharding'] is False
    report['failure']=failure=read(OUT/'failure.json')
    assert failure['phase_mismatch_rejected'] and failure['peer_departure_detected'] and failure['seconds']<10
    base=read(ROOT/'evidence/round52/results.json')['qwen-source']
    for mode in ('source','dynamic'):
        for rank,dev in enumerate(('mps','cpu')):
            key=f'{mode}-{rank}'
            r=read(OUT/(key+'.json'))
            assert r['backend']=='gloo' and r['rank']==rank and r['device']==dev and r['fallback']=='0'
            assert r['interval']==[rank*2432,(rank+1)*2432] and r['rejections']==5
            assert r['calls']['sharding/gloo_all_reduce']==21 and r['calls']['sharding/gloo_load']==1
            assert [row['n'] for row in r['rows']]==[1,17,128]
            assert all(row['relative_l2']<1e-4 and all(len(t)==6 for t in row['warm_ms']) for row in r['rows'])
            report[key]=r
        r=read(OUT/('generate-'+mode+'.json'))
        assert r['calls']['sharding/gloo_all_reduce']==32 and r['fallback']=='0' and r['device']=='mps'
        assert r['relative_l2']<1e-4 and r['sha256']==base['sha256'] and r['tokens']==base['generated']
        assert all(len(t)==3 for t in r['warm_ms'])
        report['generate-'+mode]=r
    (ROOT/'evidence/round59/results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
