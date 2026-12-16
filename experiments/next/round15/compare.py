"""Aggregate local M5 comparisons. Reject incomplete runs and mismatched outputs."""
import json
import math
from pathlib import Path
from statistics import median
from compete import ROOT, OUT, root, evidence, models, modes, pins, verify, sha
from score import record, outputs, evaluate

def cli():
    previous=json.loads((evidence/'validation.json').read_text())
    result={}
    for name in models:
        checks=result[name]={}
        for tag in ['competitors','defaults']:
            group=checks['strict' if tag=='competitors' else 'defaults']={}
            for mode in pins:
                folder=OUT/tag/name/(mode+'-mps')
                row=record(folder)
                if row['exit']:
                    errors=[s.strip() for s in (folder/'stderr.log').read_text().splitlines() if 'Error:' in s]
                    row['error']=errors[-1]
                else:
                    assert row['device']=='mps' and row['placement']
                    row['output_hashes']=outputs(name,folder)
                    assert row['output_hashes']==previous[name]['final']['source']['output_hashes']
                group[mode]=row
        for mode in ['source','dynamic']:
            folder=OUT/'final'/name/(mode+'-mps')
            row=record(folder)
            assert row['exit']==0 and row['device']=='mps' and row['placement']
            row['output_hashes']=outputs(name,folder)
            assert row['output_hashes']==previous[name]['final'][mode]['output_hashes']
            checks['strict'][mode]=row
        if name=='rvm':
            folder=OUT/'competitors/rvm/native-mps'
            row=record(folder)
            assert row['exit']==0 and row['device']=='mps' and row['placement']['frames']==12
            row['checks']=evaluate(name,OUT/'release/rvm/native-cpu',folder)
            row['output_hashes']=outputs(name,folder)
            assert row['output_hashes']==checks['strict']['source']['output_hashes']
            checks['strict']['native']=row
    return result

def timings(key,j):
    order=[]
    for i in range(5):
        start=(i*2+j)%5
        order.append(modes[start:]+modes[:start])
    runs={mode:[json.loads((root/f'{key}-{i}-{mode}.json').read_text()) for i in range(5)] for mode in modes}
    reference=runs['native'][0]
    summary={}
    for mode,rows in runs.items():
        if any('error' in row for row in rows):
            assert mode in pins and all(row['exit']!=0 for row in rows)
            summary[mode]=dict(passed=0,errors=sorted(set(r['error'] for r in rows)))
            continue
        for row in rows:
            for k in ('input_hash','output_hashes','dtype','shape','layers','script_constants','torch'):
                assert row[k]==reference[k], (key,mode,k)
            assert row['dtype']=='torch.float32' and row['layers'] and row['fallback']=='0'
            assert row['torch']=='2.9.1' and (key!='rvm' or row['script_constants']>0)
            assert len(row['samples_ms'])==12 and all(math.isfinite(t) and t>0 for t in row['samples_ms'])
            assert median(row['samples_ms'])==row['median_ms']
        ts=[r['median_ms'] for r in rows]
        summary[mode]=dict(passed=5,median_ms=median(ts),range_ms=[min(ts),max(ts)],
            median_setup_s=median(r['setup_s'] for r in rows),
            median_peak_rss_mib=median(r['rss_bytes'] for r in rows)/2**20,
            latency_vs_native_pct=100*(median(ts)/summary['native']['median_ms']-1) if mode!='native' else 0,
            matches_native=True)
    print(key)
    for mode,r in summary.items():
        if r['passed']:
            print('  %-12s %6.3f [%6.3f,%6.3f] %+5.2f%%  %4.2fs  %3.0fMiB' %
                  (mode,r['median_ms'],*r['range_ms'],r['latency_vs_native_pct'],r['median_setup_s'],r['median_peak_rss_mib']))
        else:print(' ',mode,'failed')
    return dict(order=order,summary=summary,runs=runs)

def main():
    verify()
    base=Path(__file__).resolve().parent
    data=dict(host='Apple M5, 10 GPU cores, 32 GB, macOS 26.6.2',torch='2.9.1',
              metalport_base='3a44f2000936b5d357a47990269bda84f4a51e7e',
              local_sha256={str(f.relative_to(ROOT)):sha(f) for f in
                            [ROOT/'metalport/compat.py',ROOT/'metalport/placement.py',base/'lock.json',*sorted(base.glob('*.py'))]},
              competitors=pins,archive_sha256={k:sha(ROOT/'.cache/compare'/(k+'.tgz')) for k in pins},
              validation_sha256=sha(evidence/'validation.json'),
              protocol=dict(cli='Unchanged CUDA scripts. Native RVM uses --device mps. Strict fallback=0. Defaults import shim first with fallback unset. All loads weights-only.',
                resident='Fresh processes. CPU checkpoint map. FP32, implicit fallback disabled. 3 warmups after placement check, 12 synchronized calls. Median of 5 process medians. Setup from torch import to synchronized ready. Peak process RSS.',
                retina='First harness used torch.tensor for the mean. TorchDevice redirected that factory to MPS. Exclude this series from the main table.',
                retina_cpu='All five configurations use a NumPy-backed mean on CPU before moving the final input to MPS.',
                rvm='Frozen TorchScript',rvm_eager='No TorchScript, same input and weights. Separate diagnostic.'),
              cli=cli(),resident={})
    for batch in [list(models),['rvm_eager','retina_cpu']]:
        for j,key in enumerate(batch):
            data['resident'][key]=timings(key,j)
    def ref(key):return data['resident'][key]['runs']['native'][0]
    assert ref('retina')['output_hashes']==ref('retina_cpu')['output_hashes']
    assert ref('retina')['input_hash']==ref('retina_cpu')['input_hash']
    assert ref('rvm')['input_hash']==ref('rvm_eager')['input_hash']
    text=json.dumps(data,indent=2,allow_nan=False)+'\n'
    assert not any(pattern in text for pattern in ('/Users/','/opt/','/private/','.cache/','/tmp/'))
    (evidence/'competitors.json').write_text(text)

if __name__=='__main__':
    main()
