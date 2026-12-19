"""Validate trial data and suggest only exact-output, lower-latency configurations."""
import argparse
import json
from math import isfinite
from pathlib import Path
from statistics import median

from validation.gguf.benchmark import profile_flags


def summarize(records):
    base=records['plain']
    result={}
    inputs={}
    reference={}
    for profile,data in sorted(records.items(),key=lambda item:item[0]!='plain'):
        if (profile!=data['profile'] or data.get('metal_sha256')!=base.get('metal_sha256') or
                any(data[k]!=base[k] for k in ('model','server_hash','context','cpu_ple'))):
            raise ValueError('mixed runner or model settings')
        groups={}
        for r in data['rows']:
            case=r['case']
            ident=(r['input_hash'],r['prompt_n'],r['predicted_n'])
            if profile=='plain':
                inputs.setdefault(case,ident)
                reference.setdefault(case,r['output_hash'])
                if reference[case]!=r['output_hash']:
                    raise ValueError('unstable plain decoding')
            if inputs.get(case)!=ident:
                raise ValueError('mismatched inputs or generation lengths')
            for key in ('prompt_n','predicted_n','predicted_per_second','wall_ms','prompt_ms','predicted_ms'):
                if not isfinite(r[key]) or r[key]<=0:
                    raise ValueError('invalid measurement')
            if not 0<=r.get('draft_n_accepted',0)<=r.get('draft_n',0):
                raise ValueError('invalid draft counters')
            groups.setdefault(case,[]).append(r)
        if not inputs or set(inputs)!=set(groups):
            raise ValueError('missing prompt')
        cases={}
        for case,rows in groups.items():
            if profile!='plain' and len(rows)!=result['plain']['cases'][case]['runs']:
                raise ValueError('inconsistent repeats')
            cases[case]=dict(runs=len(rows),
                exact=sum(r['output_hash']==reference[case] for r in rows),
                tok_s=median(r['predicted_per_second'] for r in rows),
                pp_s=median(1000*r['prompt_n']/r['prompt_ms'] for r in rows),
                ms=median(r['wall_ms'] for r in rows),
                draft=sum(r.get('draft_n',0) for r in rows),
                accepted=sum(r.get('draft_n_accepted',0) for r in rows))
        ms=sum(v['ms'] for v in cases.values())
        exact=all(v['runs']==v['exact'] for v in cases.values())
        if profile=='recheck' and not exact:
            raise ValueError('plain control changed outputs')
        result[profile]=dict(ms=ms,exact=exact,cases=cases,options=profile_flags(profile))
    # A later, faster control can expose frequency drift. Never promote either
    # control or give speculative decoding credit when no draft was accepted.
    controls=[result[p] for p in ('plain','recheck') if p in result]
    baseline=min(controls,key=lambda x:x['ms'])
    for profile,config in result.items():
        cases=config['cases']
        active=('--spec-type' not in config['options'] or any(v['accepted'] for v in cases.values()))
        config['wall_speedup']=baseline['ms']/config['ms']
        config['eligible']=(config['exact'] and active and bool(config['options'])
                    and config['ms']<=.97*baseline['ms']
                    and all(v['runs']>=3 and v['ms']<=1.05*baseline['cases'][k]['ms']
                            for k,v in cases.items()))
    pick=min((p for p,v in result.items() if v['eligible']),key=lambda p:result[p]['ms'],default='plain')
    return dict(profiles=result,control='plain' if baseline is result['plain'] else 'recheck',
                recommended=pick,options=result[pick]['options'])


def select(suites):
    """Require every suite to accept the same options on matching model and build."""
    if not suites:
        raise ValueError('no measurements')
    first=suites[0]['plain']
    if any(s['plain'].get('metal_sha256')!=first.get('metal_sha256') for s in suites) or any(s['plain'][k]!=first[k] for s in suites
           for k in ('server_hash','model','context','cpu_ple')):
        raise ValueError('cannot combine different runners or models')
    scores=[summarize(s)['profiles'] for s in suites]
    candidates=sorted(set.intersection(*(set(s) for s in scores)))
    valid=[p for p in candidates if all(s[p]['eligible'] for s in scores)]
    winner=max(valid,key=lambda p:min(s[p]['wall_speedup'] for s in scores),default='plain')
    return dict(profile=winner,options=profile_flags(winner))


def read_trials(directory):
    return {p.stem:json.loads(p.read_bytes()) for p in sorted(directory.glob('*.json'))}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    parser.add_argument('--validate',type=Path,action='append',default=[])
    parser.add_argument('--save',type=Path)
    args=parser.parse_args()
    records=read_trials(args.directory)
    summary=summarize(records)
    for name,v in summary['profiles'].items():
        print(name,round(v['wall_speedup'],3),[(k,round(r['tok_s'],1),r['exact'],r['accepted'],r['draft'])
                                   for k,r in v['cases'].items()])
    decision=select([records]+[read_trials(d) for d in args.validate])
    print('Selection across all supplied suites',decision)
    if args.save:
        report=dict(summary=summary,selection=decision,records=records)
        args.save.write_text(json.dumps(report,allow_nan=False,indent=2)+'\n')
