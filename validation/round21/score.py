"""Aggregate raw launch records and compare fixed inputs. No model or media export."""
import json
from statistics import median

import numpy as np

from run import COMP, ROOT, OUT, CACHE, prepare, sha, write

E = ROOT/'evidence/round21'
MODES = ['source','dynamic']
JOBS = ['style','fixed','softmax','gemm','quant']


def read(path):
    return json.loads(path.read_bytes())


def data(tag,key,mode):
    d = OUT/tag/key/mode
    row = read(d/'status.json')
    if tag=='before':
        assert row['exit']!=0 and row['error'] in (
            'OSError: CUDA_HOME environment variable is not set. Please set it to your CUDA install root.',
            "ModuleNotFoundError: No module named 'triton'")
        return row
    assert row['exit']==0 and row['fallback']=='0' and row['device']==('cpu' if mode=='cpu' else 'mps')
    if key in ('style','fixed'):
        assert row['sha256']==sha(d/('result.npy' if key=='fixed' else 'sample/000000.png'))
        if mode!='cpu':
            count = 7 if key=='fixed' else 1
            assert row['calls']['upfirdn2d/torch']==16*count
            assert row['calls']['fused_bias_act/torch']==25*count
    else:
        assert len(row['trials'])==dict(softmax=8,gemm=4,quant=6)[key]
        if mode!='cpu':
            if key=='quant':
                assert row['calls']['e4m3.unpack/metal'] and row['calls']['e4m3.pack/metal']
                assert row['encoded_values']==108450 and row['decoded_codes']==256
            for trial in row['trials']:
                assert all(len(ms)==8 for ms in trial['ms'])
    return row


def measure():
    report = {}
    for key in JOBS:
        group = dict(cpu=data('final',key,'cpu'))
        report[key] = group
        if key!='fixed':
            group['before'] = {m:data('before',key,m) for m in ['source',*COMP]}
        for mode in MODES:
            rounds = ['final'] if key=='style' else ['final','rev','repeat']
            trials = [data(tag,key,mode) for tag in rounds]
            group[mode] = dict(trials=trials)
            if key=='style':
                assert all(row['layers']==group['cpu']['layers'] for row in trials)
                continue
            if key=='fixed':
                assert all(row['latent_sha256']==group['cpu']['latent_sha256'] for row in trials)
                assert len({row['sha256'] for row in trials})==1
                med = median(median(row['ms']) for row in trials)
            else:
                med = [[median(values) for values in zip(*(t['median_ms'] for t in tests))]
                       for tests in zip(*(row['trials'] for row in trials))]
            group[mode]['median_ms'] = med
            print(key,mode,med)
    assert report['fixed']['source']['trials'][0]['sha256']==report['fixed']['dynamic']['trials'][0]['sha256']
    a,b = [np.load(OUT/'final/fixed'/m/'result.npy').astype(np.float64) for m in ('source','cpu')]
    mse = np.mean((a.clip(-1,1)-b.clip(-1,1))**2)
    stats = dict(mae=float(abs(a-b).mean()),max_abs=float(abs(a-b).max()),
                 psnr_clipped_db=float(10*np.log10(4/mse)))
    assert stats['psnr_clipped_db']>70 and stats['max_abs']<.001
    print(stats)
    report['fixed']['comparison'] = stats
    for name in ('softmax','gemm','quant'):
        rows = [t for mode in MODES for group in report[name][mode]['trials'] for t in group['trials']]
        if name=='quant':
            print(name,max(t['vs_fp8_cpu']['relative_l2'] for t in rows))
            for t in rows[:6]:
                print(t['layer'],t['scale_fmt'],t['vs_original_fp32']['relative_l2'])
        else:
            print(name,max(t['max_abs'] for t in rows),max(t['relative_l2'] for t in rows))
    return report


def regress():
    assert read(E/'regression.json')==read(ROOT/'evidence/round20/regression.json')
    checks = {}
    for key in ('tiny','tiny2','cuda','splat'):
        for mode in MODES:
            group = 'inputs' if key in ('tiny','tiny2') else 'RubberWhale'
            a,b = [ROOT/'outputs/round19'/tag/key/group/mode for tag in ('current','aftertiles')]
            row = read(b/'status.json')
            assert row['exit']==0 and row['device']=='mps' and row['fallback']=='0'
            assert row['sha256']==sha(b/'result.npy')
            err = float(abs(np.load(a/'result.npy')-np.load(b/'result.npy')).max())
            assert err<=(0 if group=='inputs' else 1e-5)
            checks[key+'/'+mode] = dict(max_abs=err,sha256=row['sha256'])
    prev = read(ROOT/'evidence/round20/results.json')
    for key in (*prev['models'],*prev['kernels']):
        for mode in MODES:
            folder = ROOT/'outputs/round20/aftertiles'/key/mode
            row = read(folder/'status.json')
            assert row['exit']==0 and row['device']=='mps'
            if key in prev['models']:
                before = prev['models'][key]['trials'][mode]['final']
                for label in ('input_sha256','output_sha256','calls'):
                    assert row[label]==before[label]
                assert sha(folder/'result.npy')==row['output_sha256']
                checks[key+'/'+mode] = row['output_sha256']
            else:
                assert row['trials']==prev['kernels'][key]['after'][mode]['trials']
                checks[key+'/'+mode] = row['calls']
    return checks


if __name__=='__main__':
    prepare()
    report = dict(host='M5 10-core GPU, 32 GB, macOS 26.6.2',
                  competitors=read(ROOT/'evidence/round15/competitors.json')['competitors'],
                  results=measure(),previous=regress())
    for key,folder in [('runtime',ROOT/'metalport'),('before',CACHE/'before/metalport')]:
        report[key] = {f.name:sha(f) for f in sorted(folder.iterdir()) if f.suffix in ('.py','.metal','.cu')}
    assert report['before']==read(ROOT/'evidence/round20/results.json')['runtime']
    write(E/'results.json',report)
