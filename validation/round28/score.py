"""Check raw outputs before reporting Mamba-2 support."""
from pathlib import Path
import json
import re
import statistics
import torch
from run import ROOT, OUT, B, LOCK, REV, WEIGHT_REV, sha


def read(p):
    return json.loads(p.read_bytes())


def runtime(root):
    return {p.name:sha(p) for p in sorted((root/'metalport').iterdir()) if p.suffix in ('.py','.metal','.cu')}


def load(p):
    return torch.load(p,map_location='cpu',weights_only=True)


def compare(x,y,logits=True):
    x,y=x.float(),y.float()
    assert x.shape==y.shape and x.isfinite().all() and y.isfinite().all()
    d=dict(max_abs=float((x-y).abs().max()),relative_l2=float((x-y).norm()/y.norm()))
    if logits:
        d.update(top1=int((x.argmax(-1)==y.argmax(-1)).sum()),tokens=y.argmax(-1).numel())
    return d


def main():
    old=read(ROOT/'evidence/round27/results.json')
    assert old['runtime']==runtime(B/'before')
    assert re.search(r'Ran 199 tests .*\n\nOK\n',(OUT/'tests.log').read_text())
    other=read(ROOT/'evidence/round15/competitors.json')
    for mode,h in other['archive_sha256'].items():
        assert sha(ROOT/f'.cache/compare/{mode}.tgz')==h
    report=dict(tests=199,runtime=runtime(ROOT),host=old['host'],regression={},pins=LOCK,revision=REV,
                weights=WEIGHT_REV,competitors=other['competitors'],cli={},full={})
    for mode in ('before','mpsify','TorchDevice'):
        r=read(OUT/f'initial/{mode}/cli/status.json')
        assert r['exit'] and "No module named 'triton'" in r['error']
        report['cli'][mode]=r
    for mode in ('cpu','source','dynamic'):
        folder=OUT/'initial'/mode
        gpu=mode!='cpu'
        key='grouped_scan/'+('metal' if gpu else 'torch')
        full=read(folder/'full/status.json')
        assert full['exit']==0 and full['calls'][key] and full['fallback']=='0'
        for i,row in enumerate(full['rows']):
            name=f'full/out{i}.pt'
            a=load(folder/name)
            b=load(OUT/'initial/cpu'/name)
            for k in ('state','logits'):
                err=compare(a[k],b[k],k=='logits')
                assert err['relative_l2']<.001,err
                row[k+'_vs_cpu']=err
            print(mode,row['tokens'],row['logits_vs_cpu'],row['state_vs_cpu'])
        report['full'][mode]=full
        trials=[]
        for tag in (('initial','b','c') if gpu else ('initial',)):
            p=OUT/tag/mode/'cli'
            r=read(p/'status.json')
            assert r['exit']==0 and r['calls'][key]==768 and r['calls']['cuda_graph/eager']==4
            assert r['fallback']=='0' and r['device']==('mps' if gpu else 'cpu')
            r['ms']=int(re.search(r'decoding time: (\d+)ms',(p/'stdout.log').read_text())[1])
            r['vs_cpu']=compare(load(p/'cli.pt'),load(OUT/'initial/cpu/cli/cli.pt'))
            assert r['vs_cpu']['top1']==8 and r['vs_cpu']['relative_l2']<.05
            trials.append(r)
        print(mode,trials[0]['vs_cpu'])
        report['cli'][mode]=dict(trials=trials,median_ms=statistics.median(t['ms'] for t in trials))
        if gpu:
            for k in ('lm','other','tiny','tiny2'):
                if k.startswith('tiny'):
                    path=ROOT/'outputs/round19'
                    f=f'{k}/inputs/{mode}/result.npy'
                    prev=sha(path/'current'/f)
                else:
                    path=ROOT/'outputs/round18'
                    f=f'{k}/{mode}/logits.npy'
                    prev=read(ROOT/'evidence/round18/cli.json')['results'][k]['candidate/'+mode]['sha256']
                h=sha(path/'scan28'/f)
                assert prev==h
                report['regression'][f'{k}/{mode}']=h
    (ROOT/'evidence/round28/results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
