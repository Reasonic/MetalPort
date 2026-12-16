"""Aggregate only checked, synchronized trials. Keep upstream media and logs private."""
import json
from statistics import median

import numpy as np

from run import COMP, HERE, KERNELS, OUT, ROOT, sha, verify, write

E = ROOT/'evidence/round20'
MODES = ['source','dynamic']


def read(f):
    return json.loads(f.read_bytes())


def status(tag,key,mode):
    d = OUT/tag/key/mode
    row = read(d/'status.json')
    if row['exit']:
        assert row['error'] in ("ModuleNotFoundError: No module named 'triton'",
                                'RuntimeError: MPS: Unsupported Border padding mode')
        return row
    assert row['device']==('cpu' if mode=='cpu' else 'mps')
    if 'output_sha256' in row:
        for item,filename in [('output','result.npy'),('input','input.npy')]:
            assert sha(d/filename)==row[item+'_sha256']
        if mode!='cpu':
            assert len(row['ms'])==7
            row['median_ms'] = median(row['ms'])
    return row


def models():
    data = {}
    for key in ['spy','depth','dino']:
        start = 'control' if key=='depth' else 'before'
        cpu = status(start,key,'cpu')
        ref = np.load(OUT/start/key/'cpu/result.npy').astype(np.float64)
        base = status(start,key,'source')
        assert base['exit']==0 and base['input_sha256']==cpu['input_sha256']
        y = np.load(OUT/start/key/'source/result.npy').astype(np.float64)
        assert np.isfinite(y).all() and y.shape==ref.shape
        diff = y-ref
        metrics = dict(max_abs=float(abs(diff).max()),mae=float(abs(diff).mean()),
                       relative_l2=float(np.linalg.norm(diff)/np.linalg.norm(ref)))
        assert metrics['relative_l2'] < 1e-4
        if key=='spy':
            metrics['mean_epe_px'] = float(np.linalg.norm(diff,axis=1).mean())
        if key=='dino':
            metrics['cosine'] = list((ref*y).sum(1)/(np.linalg.norm(ref,axis=1)*np.linalg.norm(y,axis=1)))
        group = dict(cpu=cpu,metrics=metrics,trials={},medians_ms={})
        data[key] = group
        for mode in MODES + COMP + ([] if key=='spy' else ['native']):
            if key=='spy':
                tags = ['before','r2','r3','final'] if mode in MODES else ['before']
                choices = {'default':['r2','r3','final']} if mode in MODES else {}
            elif mode in MODES:
                tags = [start,'r1','r2','r3','final','final2','final3','width']
                choices = {'forced':['r1','r2','r3'],'default':['final','final2','final3']}
            else:
                tags = ['final3','match1','match2'] if key=='dino' and mode=='TorchDevice' else [start,'r2','r3']
                choices = {'default':tags}
            rows = {}
            group['trials'][mode] = rows
            for tag in tags:
                row = status(tag,key,mode)
                rows[tag] = row
                if not choices:
                    assert row['exit'] and key=='spy' and mode in COMP
                    continue
                assert row['exit']==0 and row['input_sha256']==cpu['input_sha256']
                assert row['output_sha256']==base['output_sha256']
                if key=='spy':
                    assert row['calls']['grid_sample/border']==6
                else:
                    assert row['calls'].get('memory_efficient_attention/sdpa',0)==(
                        12 if mode in MODES and (tag=='width' or tag in choices.get('forced',[])) else 0)
            for policy,selected in choices.items():
                group['medians_ms'][mode+'/'+policy] = median(rows[t]['median_ms'] for t in selected)
        print(key,metrics,group['medians_ms'])
    return data


def kernels():
    data = {}
    for key in KERNELS.values():
        before = {m:status('before',key,m) for m in ['source',*COMP]}
        assert all(r.get('error')=="ModuleNotFoundError: No module named 'triton'" for r in before.values())
        after = {m:status('verified',key,m) for m in ['cpu',*MODES]}
        for row in after.values():
            assert len(row['trials'])==row['calls']['triton.pointwise/torch']==10
        data[key] = dict(before=before,after=after)
    return data


def prior():
    assert read(E/'regression.json')==read(ROOT/'evidence/round19/regression.json')
    result = {}
    for k in ('tiny','tiny2','cuda','splat'):
        for mode in MODES:
            folder = 'inputs' if k in ('tiny','tiny2') else 'RubberWhale'
            a,b = [ROOT/'outputs/round19'/tag/k/folder/mode for tag in ['current','aftervector']]
            row = read(b/'status.json')
            assert row['exit']==0 and row['device']=='mps' and row['fallback']=='0'
            assert row['sha256']==sha(b/'result.npy')
            diff = float(abs(np.load(a/'result.npy')-np.load(b/'result.npy')).max())
            assert diff <= (0 if folder=='inputs' else 1e-5)
            result[k+'/'+mode] = dict(max_abs=diff,prior=sha(a/'result.npy'),current=row['sha256'])
    return result


if __name__=='__main__':
    verify()
    report = dict(host='Apple M5, 10 GPU cores, 32 GB, macOS 26.6.2',fallback='0',
                  competitors=read(ROOT/'evidence/round15/competitors.json')['competitors'],
                  runtime={p.name:sha(p) for p in sorted((ROOT/'metalport').iterdir())
                           if p.suffix in ('.py','.cu','.metal')},
                  before={p.name:sha(p) for p in sorted((ROOT/'.cache/round20/before/metalport').iterdir())
                          if p.suffix in ('.py','.cu','.metal')},
                  models=models(),kernels=kernels())
    report['prior_vision'] = prior()
    write(E/'results.json',report)
