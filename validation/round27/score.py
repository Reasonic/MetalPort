"""Verify the measured payload, comparison reports and earlier controls."""
import json
import hashlib
import re
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round27'


def read(p):
    return json.loads(p.read_bytes())


def runtime(root):
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((root/'metalport').iterdir())
            if p.suffix in ('.py','.metal','.cu')}


def main():
    old=read(ROOT/'evidence/round26/results.json')
    assert old['runtime']==runtime(ROOT/'.cache/round27/before')
    assert re.search(r'Ran 196 tests .*\n\nOK\n',(OUT/'tests.log').read_text())
    report=dict(tests=196,runtime=runtime(ROOT),host=old['host'],regression={})
    for mode in ('source','dynamic'):
        numeric=read(OUT/f'numeric-{mode}.json')
        assert numeric['calls']['attention/bf16_to_fp32']==27
        report['numeric-'+mode]=numeric
        for model in ('qwen','minilm'):
            for kind in ('fp8','bf16'):
                k=f'{kind}-{model}-{mode}'
                trial=read(OUT/(k+'.json'))
                assert trial['device']=='mps' and trial['fallback']=='0' and len(trial['rows'])==3
                if kind=='fp8':
                    assert trial['exact_decoded_weights'] and trial['calls']['e5m2.unpack/metal']==trial['matrices']
                else:
                    assert all(t['exact_vs_native_bf16'] for t in trial['rows'])
                report[k]=trial
        for key in ('dino','depth','quant'):
            folder=ROOT/'outputs'/('round21' if key=='quant' else 'round20')
            row=read(folder/'precision27'/key/mode/'status.json')
            prev=read(folder/'final'/key/mode/'status.json')
            assert row['device']=='mps' and row['exit']==0
            if key=='quant':
                assert len(row['trials'])==6 and row['calls']==prev['calls'] and row['fallback']=='0'
            else:
                assert row['output_sha256']==prev['output_sha256']
            report['regression'][key+'-'+mode]=row
    (ROOT/'evidence/round27/results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
