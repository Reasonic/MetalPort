"""Validate shared-document trial pairs and retain token hashes instead of text."""
import argparse
import json
from pathlib import Path
from statistics import median
from math import isfinite


def score(record):
    shared=record['shared']
    pairs=shared['pairs']
    if not pairs or shared['prime'].get('cache_n',0)!=0:
        raise ValueError('missing pairs or cached initial request')
    outputs={}
    for pair in pairs:
        h,c=pair['reused'],pair['fresh']
        if (h['input_hash']!=c['input_hash'] or pair['exact']!=(h['output_hash']==c['output_hash'])
                or h['predicted_n']!=c['predicted_n'] or c['cache_n']!=0
                or not 0<=h['cache_n']<c['prompt_n'] or h['cache_n']+h['prompt_n']!=c['prompt_n']
                or any(not isfinite(p['wall_ms']) or p['wall_ms']<=0 for p in (h,c))):
            raise ValueError('inconsistent sample')
        if outputs.setdefault(c['input_hash'],c['output_hash'])!=c['output_hash']:
            raise ValueError('unstable fresh control')
    fresh,reused=[median(p[field]['wall_ms'] for p in pairs) for field in ('fresh','reused')]
    return dict(fresh_ms=fresh,reused_ms=reused,speedup=fresh/reused,questions=len(outputs),
                pairs=len(pairs),matches=sum(p['exact'] for p in pairs),
                cache_hits=sum(p['reused']['cache_n']>0 for p in pairs))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    rows={p.stem:json.loads(p.read_bytes()) for p in sorted(args.directory.glob('*.json'))}
    if 'plain' not in rows:
        raise ValueError('missing plain control')
    summary={k:score(v) for k,v in rows.items()}
    print(summary)
    args.output.write_text(json.dumps(dict(summary=summary,records=rows),indent=2,allow_nan=False)+'\n')
