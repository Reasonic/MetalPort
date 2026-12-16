import json
import hashlib
import re
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round54'


def read(p):
    return json.loads(p.read_bytes())


def runtime(root):
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((root/'metalport').iterdir())
            if p.suffix in ('.py','.metal','.cu')}


def main():
    prev=read(ROOT/'evidence/round53/results.json')
    assert prev['runtime']==runtime(ROOT/'.cache/round54/before')
    assert re.search(r'Ran 265 tests .*\n\nOK\n',(OUT/'tests.log').read_text())
    report=dict(runtime=runtime(ROOT),host=prev['host'],tests=265)
    import numpy as np
    msg='Incompatible lengths, heads or head dimensions'
    assert msg in (OUT/'before.log').read_text()
    report['prior_failure']=msg
    report['lock']=read(ROOT/'validation/round54/lock.json')
    for mode in ('source','dynamic'):
        r=read(OUT/(mode+'.json'))
        assert r['device']=='mps' and r['fallback']=='0' and r['mode']==mode
        assert r['calls']['flashinfer/prefill']==720 and r['exact']
        assert all(len(x)==3 for x in r['warm_ms'])
        frames=np.load(OUT/(mode+'.npy'))
        assert list(frames.shape)==r['shape']==[9,192,320,3]
        assert hashlib.sha256(frames.tobytes()).hexdigest()==r['frames_sha256']
        report[mode]=r
    assert report['source']['frames_sha256']==report['dynamic']['frames_sha256']
    (ROOT/'evidence/round54/results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
