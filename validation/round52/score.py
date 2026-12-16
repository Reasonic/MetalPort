import json
import hashlib
import re
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round52'


def read(p):
    return json.loads(p.read_bytes())


def runtime(root):
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((root/'metalport').iterdir())
            if p.suffix in ('.py','.metal','.cu')}


def main():
    prev=read(ROOT/'evidence/round51/results.json')
    assert prev['runtime']==runtime(ROOT/'.cache/round52/before')
    assert re.search(r'Ran 262 tests .*\n\nOK\n',(OUT/'tests.log').read_text())
    report=dict(runtime=runtime(ROOT),host=prev['host'],tests=262,before=read(OUT/'before.json'))
    assert report['before']['review']>0
    for mode in ('source','dynamic'):
        r=read(OUT/(mode+'.json'))
        assert r['device']=='mps' and r['fallback']=='0' and r['mode']==mode
        assert len(r['rows'])==30 and r['calls']['flashinfer/prefill']==168 and r['calls']['flashinfer/decode']==42
        for row in r['rows']:
            assert len(row['ms'])==6 and row['relative_l2']<{'torch.float32':2e-5,'torch.float16':.003,'torch.bfloat16':.02}[row['dtype']]
        report[mode]=r
        q=read(OUT/('qwen-'+mode+'.json'))
        assert q['device']=='mps' and q['fallback']=='0' and q['mode']==mode
        assert q['relative_l2']<1e-4 and len(q['generated'])==8
        assert q['calls']['flashinfer/prefill']==120 and q['calls']['flashinfer/decode']==840
        assert all(len(times)==4 for times in q['warm_ms'].values())
        report['qwen-'+mode]=q
    assert report['qwen-source']['generated']==report['qwen-dynamic']['generated']
    for mode in ('mpsify','TorchDevice'):
        row=read(OUT/(mode+'.json'))
        assert row['missing']=='flashinfer'
        row['revision']=read(ROOT/'evidence/round15/competitors.json')['competitors'][mode]
        report[mode]=row
    (ROOT/'evidence/round52/results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
