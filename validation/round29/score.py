"""Verify detection agreement and reduce synchronized forward timings."""
from pathlib import Path
import hashlib
import json
import statistics
import re

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round29'


def read(p):
    return json.loads(p.read_bytes())


def runtime(root):
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((root/'metalport').iterdir())
            if p.suffix in ('.py','.metal','.cu')}


def main():
    prev=read(ROOT/'evidence/round28/results.json')
    assert runtime(ROOT/'.cache/round29/before')==prev['runtime']
    assert re.search(r'Ran 202 tests .*\n\nOK\n',(OUT/'tests.log').read_text())
    cpu=read(OUT/'cpu.json')
    native=read(OUT/'native.json')
    report=dict(tests=202,host=prev['host'],runtime=runtime(ROOT),cpu=cpu,rounds={},median_ms={},
                order=[['native','source','dynamic'],['dynamic','source','native'],['source','native','dynamic']])
    for mode in ('native','source','dynamic'):
        runs=[]
        for tag in ('','b','c'):
            r=read(OUT/tag/(mode+'.json'))
            assert r['fallback']=='0' and r['device']=='mps' and r['sha256']==cpu['sha256']
            assert len(r['placement'])==3 and set(r['placement'].values())=={12}
            if mode!='native':
                assert r['calls']['roi_align/metal']==12 and r['calls']['nms/torchvision']>0
            assert len(r['images'])==2
            for i,row in enumerate(r['images']):
                ref=cpu['images'][i]
                assert len(row['ms'])==5 and len(row['labels'])>0
                assert all(row[k]==native['images'][i][k] for k in ('boxes','labels','scores'))
                assert row['labels']==ref['labels']
                row['max_box_error_px']=max(abs(v-w) for b,c in zip(row['boxes'],ref['boxes'],strict=True)
                                             for v,w in zip(b,c,strict=True))
                row['max_score_error']=max(abs(v-w) for v,w in zip(row['scores'],ref['scores'],strict=True))
                assert row['max_box_error_px']<.01 and row['max_score_error']<1e-4
            runs.append(r)
        report['rounds'][mode]=runs
        report['median_ms'][mode]=[statistics.median(t['images'][i]['median_ms'] for t in runs) for i in (0,1)]
    print(report['median_ms'])
    print([(row['max_box_error_px'],row['max_score_error']) for row in runs[0]['images']])
    (ROOT/'evidence/round29/results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
