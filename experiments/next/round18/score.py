"""Require verified device placement, outputs and isolated timings for each row."""
from run import *
from bench import base, modes, order
from scipy.io import wavfile
import statistics
import numpy as np
import math

def write(name,data):
    text=json.dumps(data,indent=2,allow_nan=False)+'\n'
    assert all(s not in text for s in ['/Users/','/opt/','/private/','.cache/'])
    (E/name).write_text(text)

def compare(a,b):
    assert np.isfinite(a).all() and np.isfinite(b).all() and a.shape==b.shape and a.std()>0 and b.std()>0
    a,b=a.astype(float),b.astype(float)
    e=np.abs(a-b)
    rel=float(np.linalg.norm(e)/np.linalg.norm(a))
    return dict(max_abs=float(e.max()),relative_l2=rel,snr_db=float(-20*np.log10(rel)) if rel else None)

def tokens(a,b):
    d=compare(a,b)
    assert a.shape==(8,50280) and np.array_equal(a.argmax(-1),b.argmax(-1))
    assert d['relative_l2']<.01
    d['greedy_ids']=b.argmax(-1).tolist()
    return d

def load(f):return np.load(f,allow_pickle=False)

def cli():
    verify()
    results={}
    for k in cases:
        results[k]={}
        for group,placements in [('initial',['source','dynamic']),('candidate',['source','dynamic']),
                                  ('other',others),('defaults',others)]:
            if group=='initial' and not (OUT/group).exists():continue
            for m in placements:
                path=OUT/group/k/m
                d=results[k][group+'/'+m]=json.loads((path/'status.json').read_text())
                if group!='candidate':
                    assert d['exit'] and 'error' in d
                    continue
                assert not d['exit'] and d['device']=='mps' and d['fallback']=='0'
                counts=d['routes']
                if k=='voice':
                    assert counts['alias_free/metal']==d['placement']['Activation1d']==146
                    ref=OUT/'reference/voice/torch'
                    d['audio']={}
                    for f in sorted((ref/'audio').glob('*.wav')):
                        p=path/'audio'/f.name
                        sr,a=wavfile.read(f)
                        rate,b=wavfile.read(p)
                        assert rate==sr==22050 and a.dtype==b.dtype==np.int16 and len(a)==44288
                        q=compare(a,b)
                        assert q['max_abs']<=1 and q['snr_db']>80
                        d['audio'][f.name]=dict(**q,sha256=sha(p),reference_sha256=sha(f),samples=len(a),rate=rate)
                    assert len(d['audio'])==2
                    if m=='dynamic':assert d['audio']==results[k]['candidate/source']['audio']
                else:
                    layers=24 if k=='lm' else 48
                    assert counts['gated_scan/metal']==4*layers and counts['state_update/metal']==28*layers
                    assert counts['rms_norm/torch']==32*(layers+1) and counts['cuda_graph/eager']==4
                    assert d['placement']['MambaLMHeadModel']==32
                    d['logits']=tokens(load(base/f'{k}-0-cpu.npy'),load(path/'logits.npy'))
                    d['sha256']=sha(path/'logits.npy')
                    if m=='dynamic':assert d['sha256']==results[k]['candidate/source']['sha256']
    write('cli.json',dict(results=results,source_lock_sha256=sha(HERE/'lock.json'),
          local_runtime={f.name:sha(f) for f in sorted((ROOT/'metalport').glob('*')) if f.suffix in ['.py','.metal']},
          base='3a44f2000936b5d357a47990269bda84f4a51e7e',prompt=prompt,
          protocol='Strict except defaults (shim imported first, fallback variable unset). Initial is prior local runtime. Candidate enables shared adapters. CPU references use BigVGAN PyTorch and Transformers FP32.'))
    print('Unchanged scripts and CPU references passed')

def timings():
    trials={k:{m:[] for m in modes} for k in cases}
    for k,m,i in order():
        path=base/f'{k}-{i}-{m}.json'
        row=json.loads(path.read_text())
        assert 'error' not in row and row['fallback']=='0' and row['device']=='mps'
        assert len(row['samples_ms'])==3 and all(math.isfinite(x) and x>0 for x in row['samples_ms'])
        assert row['median_ms']==statistics.median(row['samples_ms'])
        assert row['output_sha256']==sha(path.with_suffix('.npy'))
        trials[k][m].append(row)
    summary={}
    for k,group in trials.items():
        print(k)
        summary[k]={}
        control=load(base/f'{k}-0-cpu.npy')
        for m,rows in group.items():
            official=m.startswith('kernel-')
            ref=group['kernel-source' if official else 'native'][0]
            assert len(rows)==3
            for r in rows:
                assert r['input_sha256']==group['native'][0]['input_sha256']
                assert all(r[key]==ref[key] for key in ['output_sha256','precision','placement','shape','dtype'])
                if official:assert ('alias_free/metal' if k=='voice' else 'state_update/metal') in r['routes']
            out=load(base/f'{k}-0-{m}.npy')
            if k=='voice':
                quality=compare(control,out)
                assert quality['relative_l2']<.001
            else:
                quality=tokens(control,out)
                if official:assert np.array_equal(out,load(OUT/f'candidate/{k}/source/logits.npy'))
            def med(key):return statistics.median(r[key] for r in rows)
            values=[r['median_ms'] for r in rows]
            stat=summary[k][m]=dict(median_ms=med('median_ms'),range_ms=[min(values),max(values)],
                median_setup_s=med('setup_s'),median_peak_rss_mib=med('rss_bytes')/2**20,quality=quality)
            print('%16s %7.3f [%.2f %.2f] %.2fs %.0fMiB'%(m,med('median_ms'),min(values),max(values),med('setup_s'),stat['median_peak_rss_mib']))
    write('resident.json',dict(summary=summary,order=list(order()),trials=trials,
          cpu={k:json.loads((base/f'{k}-0-cpu.json').read_text()) for k in cases},cli_sha256=sha(E/'cli.json'),
          protocol='Three fresh processes per mode, rotated order. Placement check, one warmup, three synchronized calls. Portable controls use BigVGAN unfused or Transformers Mamba. Kernel modes use original BigVGAN CUDA request or state-spaces Mamba.'))
if __name__=='__main__':
    cli()
    if 'timing' in sys.argv:timings()
