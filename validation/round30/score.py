"""Validate real router choices separately from reduced synthetic model checks."""
from pathlib import Path
import hashlib
import json
import re
import torch
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round30'


def read(p):
    return json.loads(p.read_bytes())


def runtime(root):
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((root/'metalport').iterdir())
            if p.suffix in ('.py','.metal','.cu')}


def load(p):
    return torch.load(p,weights_only=True,map_location='cpu')


def rel(x,y):
    assert x.shape==y.shape and x.isfinite().all() and y.isfinite().all()
    return float((x.float()-y.float()).norm()/y.float().norm())


def compare(a,b,stable):
    results={}
    for key,row in a.items():
        ref=b[key]
        if key.startswith('router'):
            x,y=row['indices'],ref['indices']
            sets=int((x.sort(1).values==y.sort(1).values).all(1).sum())
            ordered=int((x==y).sum())
            weight=rel(row['weights'],ref['weights'])
            assert sets==64 and weight<1e-5
            if stable or key.endswith('_float32'):
                assert ordered==512
            results[key]=dict(sets_of_64=sets,ordered_of_512=ordered,weights_relative_l2=weight)
        else:
            r={name:rel(t,ref[name]) for name,t in row.items() if name!='routes'}
            routes=int((row['routes']==ref['routes']).sum())
            top=int((row['incremental'].argmax(-1)==ref['incremental'].argmax(-1)).sum())
            assert top==14
            if stable or key.endswith('_float32'):
                assert routes==88 and r['incremental']<1e-5 and r['cache']<1e-5
            if key.endswith('_float32'):
                assert max(r.values())<1e-5
            results[key]=dict(relative_l2=r,routes_of_88=routes,top_of_14=top,
                              decode_vs_prefill=rel(row['incremental'][-1],row['full']),
                              final_state_vs_prefill=rel(row['cache'],row['prefill_cache']))
    return results


def main():
    prev=read(ROOT/'evidence/round29/results.json')
    assert runtime(ROOT/'.cache/round30/before')==prev['runtime']
    assert re.search(r'Ran 208 tests .*\n\nOK\n',(OUT/'tests.log').read_text())
    report=dict(tests=208,host=prev['host'],runtime=runtime(ROOT),regression={})
    report['probes']={}
    for mode in ('source','dynamic'):
        old,new=[read(OUT/(tag+'-'+mode+'.json')) for tag in ('before','after')]
        assert all('error' in old[k] for k in ('graph','bilinear','nearest'))
        assert new['calls']['grid_adjoint/metal']==282 and new['calls']['cuda_graph/eager']==141
        assert all(max(new[k]['max_abs'])<1e-4 for k in ('graph','bilinear','nearest'))
        report['probes'][mode]=dict(before=old,after=new)
    for tag in ('stable','default'):
        folder=OUT/'stable' if tag=='stable' else OUT
        cpu=load(folder/'cpu.pt')
        report[tag]={'cpu':read(folder/'cpu.json')}
        for mode in ('source','dynamic'):
            row=read(folder/(mode+'.json'))
            assert row['device']=='mps' and row['fallback']=='0'
            assert row['calls'].get('topk/stable',0)==(116 if tag=='stable' else 0)
            row['vs_matching_cpu']=compare(load(folder/(mode+'.pt')),cpu,tag=='stable')
            report[tag][mode]=row
    cpu,gpu=[load(OUT/'trace'/(k+'-scores.pt')) for k in ('cpu','source')]
    for j,((x,i),(y,k)) in enumerate(zip(cpu,gpu,strict=True)):
        if torch.equal(i,k):
            continue
        a=int(torch.where((i!=k).any(1))[0][0])
        assert torch.equal(x[a],y[a]) and torch.equal(x[a][i[a]],y[a][k[a]])
        report['first_tie']=dict(call=j,row=a,scores=[v if np.isfinite(v) else None for v in x[a].tolist()],
                                 cpu=i[a].tolist(),mps=k[a].tolist())
        break
    assert 'first_tie' in report
    for mode in ('source','dynamic'):
        folder=ROOT/'outputs/round28'
        row=read(folder/f'coverage30/{mode}/cli/status.json')
        assert row['exit']==0 and row['calls']['cuda_graph/eager']==4 and row['calls']['grouped_scan/metal']==768
        assert torch.equal(*[load(folder/f'{t}/{mode}/cli/cli.pt') for t in ('initial','coverage30')])
        report['regression'][mode+'/mamba2']=row
        for key in ('cuda','splat'):
            base=ROOT/'outputs/round19'
            path=Path(key)/'RubberWhale'/mode
            row=read(base/'coverage30'/path/'status.json')
            assert row['device']=='mps' and row['fallback']=='0' and row['exit']==0
            assert row['calls']==read(base/'current'/path/'status.json')['calls']
            a,b=[np.load(base/tag/path/'result.npy',allow_pickle=False) for tag in ('coverage30','current')]
            assert a.shape==b.shape
            error=float(np.abs(a-b).max())
            assert error<1e-5
            report['regression'][mode+'/'+key]=dict(max_abs=error,device=row['device'],calls=row['calls'])
    (ROOT/'evidence/round30/results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(report['first_tie'],report['stable']['source']['vs_matching_cpu']['absorb_bfloat16'])


if __name__=='__main__':
    main()
