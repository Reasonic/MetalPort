"""Require matching input and output hashes for every reported latency."""
from run import json, E, sha, HERE, lock
from resident import schedule, dest, models, modes, statistics
import math

lock()
rows={k:{m:[] for m in modes} for k in models}
for i,k,m in schedule():
    d=json.loads((dest/f'{k}-{i}-{m}.json').read_text())
    assert 'error' not in d and d['fallback']=='0' and d['dtype']=='torch.float32' and d['layers']>0
    assert len(d['samples_ms'])==5 and all(math.isfinite(t) and t>0 for t in d['samples_ms'])
    assert statistics.median(d['samples_ms'])==d['median_ms']
    rows[k][m].append(d)
summary={}
for k,group in rows.items():
    ref=group['native'][0]
    print(k,ref['input_shape'])
    summary[k]={}
    for m,series in group.items():
        assert len(series)==3
        for r in series:
            for field in ['layers','input_sha256','output_sha256','input_shape','output_shape','torch']:
                assert r[field]==ref[field],(k,m,field)
        def mid(field):return statistics.median(r[field] for r in series)
        ms=mid('median_ms')
        pct=(ms/summary[k]['native']['median_ms']-1)*100 if m!='native' else 0
        summary[k][m]=dict(median_ms=ms,delta_native_pct=pct,setup_s=mid('setup_s'),peak_rss_mib=mid('rss_bytes')/2**20)
        print('%12s %7.3f %+5.2f%% %4.2fs %5d MiB'%(m,ms,pct,mid('setup_s'),mid('rss_bytes')/2**20))
report=dict(validation_sha256=sha(E/'validation.json'),harness_sha256=sha(HERE/'resident.py'),
            method='CPU fixture construction before shim activation, then GPU placement. FP32. Separate process per trial. One placement check, two warmups and five synchronized calls. Median of three process medians. Setup includes torch import, CPU fixture and placement. Peak RSS is process memory.',
            work=dict(yolo='YOLOX-S forward without grid decode or NMS',swin='SwinIR-S x2 padded butterfly',sam='SAM ViT-B image encoder only'),
            order=list(schedule()),summary=summary,trials=rows)
(E/'resident.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
