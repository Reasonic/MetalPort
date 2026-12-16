import json
import hashlib
import re
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round38'


def read(p):
    return json.loads(p.read_bytes())


def runtime(root):
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((root/'metalport').iterdir())
            if p.suffix in ('.py','.metal','.cu')}


def main():
    prev=read(ROOT/'evidence/round37/results.json')
    assert prev['runtime']==runtime(ROOT/'.cache/round38/before')
    assert re.search(r'Ran 224 tests .*\n\nOK\n',(OUT/'tests.log').read_text())
    report=dict(runtime=runtime(ROOT),host=prev['host'],tests=224,before=read(OUT/'before.json'))
    assert report['before']['native_bytes']>report['before']['redirected_bytes']
    report['timing']='Native MPS elapsed_time blocked after both event queries succeeded. Timed events disabled.'
    for mode in ('source','dynamic'):
        r=read(OUT/(mode+'.json'))
        assert r['device']=='mps' and r['fallback']=='0' and r['calls']['event/wait']==5
        assert r['after']-r['before']==4194304 and r['released']==r['before']
        assert len(r['results'])==5 and all(t['wall_ms']>0 for t in r['results'])
        r['onnx']=read(OUT/('onnx-'+mode+'.json'))
        assert r['onnx']['max_abs']<1e-4 and r['onnx']['execution']==['CPUExecutionProvider']
        report[mode]=r
    (ROOT/'evidence/round38/results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
