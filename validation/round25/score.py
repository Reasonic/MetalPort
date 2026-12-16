"""Aggregate checks without serializing model data, private logs or filesystem paths."""
from statistics import median
from pathlib import Path
import json
import re
import numpy as np
from run import ROOT, OUT, PINS, LOCK, CACHE, sha, verify


def read(path):
    return json.loads(path.read_bytes())


def runtime(root):
    return {p.name:sha(p) for p in sorted((root/'metalport').iterdir())
            if p.suffix in ('.py','.metal','.cu')}


def metrics(a,b):
    delta = np.abs(a.astype(np.float64)-b)
    return dict(mae=float(delta.mean()),max_abs=float(delta.max()),
                p99=float(np.quantile(delta,.99)),over_one_pixel=int((delta>1).sum()))


def data(tag,mode,impl):
    d = OUT/tag/mode/impl
    row=read(d/'status.json')
    assert row['exit']==0 and row['fallback']=='0' and row['observed']=={'conv':634}
    assert row['device']==('cpu' if mode=='cpu' else 'mps')
    assert row['sha256']==sha(d/'cones.npy')
    a=np.load(d/'cones.npy',allow_pickle=False)
    assert a.shape==(375,450) and np.isfinite(a).all() and a.dtype==np.float32
    return row,a


def main():
    verify()
    previous=read(ROOT/'evidence/round24/results.json')
    assert previous['runtime']==runtime(ROOT/'.cache/round25/before')
    assert re.search(r'Ran 186 tests .*\n\nOK\n',(OUT/'tests.log').read_text())
    control,cpu=data('initial','cpu','reg')
    report=dict(host=previous['host'],runtime=runtime(ROOT),tests=186,control=control,
                contracted_runtime=runtime(ROOT/'.cache/round25/contracted'),
                gather_runtime=runtime(ROOT/'.cache/round25/gather'),
                files={p.name:sha(p) for p in (CACHE/'raft/sampler').iterdir() if p.is_file()},
                commit=LOCK['commits']['raft'],competitors=PINS['competitors'],failures={})
    for mode in ['before',*PINS['competitors']]:
        row=read(OUT/'initial'/mode/'reg_cuda/status.json')
        assert row['exit'] and row['error']
        report['failures'][mode]=row
    for mode in ('source','dynamic'):
        group=report[mode]=dict(loaders=read(OUT/f'loaders-{mode}.json'))
        assert group['loaders']['rejected']==9 and len(group['loaders']['errors'])==6
        gather=data('gather0',mode,'reg_cuda')[1]
        for label,tag,impl in [('regular','strict','reg'),('gather','gather_final','reg_cuda'),
                               ('initial_regular','m','reg'),('initial_gather','gather','reg_cuda'),
                               ('contracted','m','reg_cuda'),('precise','strict','reg_cuda')]:
            rows=[]
            for i in range(3):
                row,result=data(tag+str(i),mode,impl)
                assert len(row['ms'])==4
                if impl=='reg_cuda':
                    assert row['calls']['corr_sample1d/'+('torch' if label.endswith('gather') else 'metal')]==128
                if label=='precise':
                    assert np.array_equal(result,gather)
                rows.append(row)
            assert len(set(r['sha256'] for r in rows))==1
            group[label]=dict(trials=rows,vs_cpu=metrics(result,cpu),vs_gather=metrics(result,gather),
                              median_ms=median(median(r['ms']) for r in rows))
            print(mode,label,round(group[label]['median_ms'],2),group[label]['vs_cpu'])
        for key in ('fixed','style'):
            row=read(ROOT/f'outputs/round21/coverage25/{key}/{mode}/status.json')
            old=read(ROOT/f'outputs/round21/final/{key}/{mode}/status.json')
            assert row['exit']==0 and row['device']=='mps' and row['fallback']=='0' and row['calls']==old['calls']
            if key=='fixed':
                assert row['sha256']==old['sha256']
            group[key]=row
    (ROOT/'evidence/round25/results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
