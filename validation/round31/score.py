from pathlib import Path
import json
import hashlib
import re

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round31'


def read(p):
    return json.loads(p.read_bytes())


def runtime(root):
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((root/'metalport').iterdir())
            if p.suffix in ('.py','.metal','.cu')}


def main():
    old=read(ROOT/'evidence/round30/results.json')
    assert old['runtime']==runtime(ROOT/'.cache/round31/before')
    assert re.search(r'Ran 210 tests .*\n\nOK\n',(OUT/'tests.log').read_text())
    report=dict(tests=210,host=old['host'],runtime=runtime(ROOT),before=read(OUT/'before.json'))
    assert min(report['before'].values())>0
    pins=read(ROOT/'evidence/round15/competitors.json')
    for mode in ('mpsify','TorchDevice'):
        archive=ROOT/f'.cache/compare/{mode}.tgz'
        assert hashlib.sha256(archive.read_bytes()).hexdigest()==pins['archive_sha256'][mode]
        trial=read(OUT/(mode+'.json'))
        assert trial['error']=="No module named 'cupy'"
        report[mode]=dict(**trial,revision=pins['competitors'][mode])
    for mode in ('source','dynamic'):
        trial=read(OUT/(mode+'.json'))
        assert trial['device']=='mps' and trial['fallback']=='0' and trial['calls']['cuda_subset/metal']==81
        assert len(trial['rows'])==9 and all(r['max_abs']<2e-6 for r in trial['rows'])
        report[mode]=trial
    (ROOT/'evidence/round31/results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
