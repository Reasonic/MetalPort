"""Recompute energy, compare output, and export machine-independent evidence."""
import hashlib
import json
import math
from pathlib import Path
import platform
import sys

from meter import summarize
from resident import ROOT, order, hed


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def aggregate(rows):
    """Work and energy are additive. Pool by work, not by averaging ratios."""
    total = {field: sum(r[field] for r in rows) for field in ('items','joules','seconds')}
    n, energy, seconds = total['items'], total['joules'], total['seconds']
    rates = [r['items_per_wh'] for r in rows]
    return dict(**total, watts=energy/seconds, items_per_s=n/seconds, joules_per_item=energy/n,
                items_per_wh=n*3600/energy, range_items_per_wh=[min(rates),max(rates)])


def check_trace(row):
    trace = row['seconds_watts']
    stats = summarize(trace,row['items'])
    for field, value in stats.items():
        if not math.isclose(value,row[field],rel_tol=1e-10):
            raise ValueError(f'Trace disagrees with {field}')
    gaps = [b[0]-a[0] for a,b in zip(trace,trace[1:])]
    changes = sum(a[1]!=b[1] for a,b in zip(trace,trace[1:]))
    if max(gaps)>.45 or changes<5 or stats['seconds']<8:
        raise ValueError('Stale or undersampled sensor')
    return dict(**stats,max_gap_s=max(gaps),power_changes=changes)


def collect(folder):
    import numpy as np
    trials, groups, traces = {}, {}, {}
    baselines = read(ROOT/'evidence/performance/reds4.json')
    expected = read(ROOT/'evidence/round19/resident.json')['trials']['cuda']['source'][0]
    native = np.load(folder/'hed-0-native.npy',allow_pickle=False)
    reference = np.load(folder/'splat-0-source.npy',allow_pickle=False)
    for label, group in [(f'reds-{clip}','reds') for clip in ('000','011','015','020')] + [
            (f'{k}-{i}-{m}', f'{k}-{m}') for i,k,m in order()]:
        row=read(folder/(label+'.json'))
        trace=row if group=='reds' else row['energy']
        stats=check_trace(trace)
        if group=='reds':
            assert row['device']=='mps' and row['fallback'] is False and row['items']==100
            assert row['torch']==baselines['torch'] and label=='reds-'+row['clip']
            stats['psnr_db']=row['psnr_db']
            assert abs(stats['psnr_db']-baselines['modes']['fast'][row['clip']]['psnr_db'])<.001
        else:
            assert stats['seconds']>=14
            output = folder/(label+'.npy')
            stats['sha256']=sha(output)
            a=np.load(output,allow_pickle=False)
            assert a.dtype==np.float32 and np.isfinite(a).all()
            if group.startswith('hed-'):
                assert row['matched']=='mps/float32' and row['implicit_mps_fallback'] is False
                assert row['torch']==baselines['torch'] and len(row['convolution_outputs'])==19
                assert a.shape==(1,1,320,480) and np.array_equal(a,native)
            else:
                assert row['device']=='mps' and row['fallback']=='0' and row['dtype']=='float32'
                assert row['input_sha256']==expected['input_sha256'] and row['layers']==expected['layers']
                assert stats['sha256']==row['output_sha256'] and a.shape==reference.shape==(1,3,388,584)
                stats['max_abs_vs_source']=float(abs(a-reference).max())
                assert stats['max_abs_vs_source']<1e-5
                calls=row['calls']
                assert calls['splat/metal']>=stats['items']*6
                stats['routes']=calls
                if 'calibration' in row:
                    stats['selected']=[t['selected'] for t in row['calibration']]
        traces[label]=trace['seconds_watts']
        trials[label]=stats
        groups.setdefault(group,[]).append(stats)
    summary={key:aggregate(rows) for key,rows in groups.items()}
    return summary,trials,traces


def main(folder,dest):
    summary,trials,traces=collect(folder)
    dest.mkdir(exist_ok=False,parents=True)
    raw=dest/'samples.json'
    raw.write_text(json.dumps(traces,separators=(',',':'),allow_nan=False)+'\n')
    files=['validation/energy/'+f for f in ('meter.py','reds.py','resident.py','score.py')]
    files += ['benchmark_hed.py','validation/round19/bench.py','validation/round19/run.py',
              'validation/round19/lock.json','real.lock.json','basicvsr.py']
    report=dict(sensor='SMC PSTR, whole system W, no idle subtraction', samples_sha256=sha(raw),
                samples_format='[seconds from first sample, watts]', macOS=platform.mac_ver()[0],
                torch=read(folder/'reds-000.json')['torch'], device='mps',implicit_fallback=False,
                competitor_commits=hed.PINS,source_sha256={s:sha(ROOT/s) for s in files},
                summary=summary,trials=trials)
    (dest/'results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    for name,s in summary.items():
        print(name, *(f'{k}={s[k]:.4f}' for k in ('items_per_s','watts','joules_per_item','items_per_wh')),
              'range',*(round(x) for x in s['range_items_per_wh']))


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
