"""Fetch only the experts for the recorded three-position trajectory."""
import hashlib
import json
import subprocess

from data import BASE,HERE,REV,headers,names


def fetch(lock):
    head=headers()
    for label,entry in lock.items():
        i=int(label)
        assert label==str(i) and 0<i<256
        keys=names(f'experts.{i}')
        shard,a,_,_,_=head[keys[0]]
        b=head[keys[2]+'_scale_inv'][2]
        assert (entry['shard'],entry['start'],entry['length'])==(shard,a,b-a)
        assert b-a==44050944
        path=BASE/f'e{i}.bin'
        if not path.exists() or path.stat().st_size!=b-a:
            url=f'https://huggingface.co/deepseek-ai/DeepSeek-V3/resolve/{REV}/{shard}?part=block3e{i}'
            subprocess.run(['curl','--proto','=https','-fsSL','--connect-timeout','15','--max-time','90',
                            '--retry','2','--range',f'{a}-{b-1}','--max-filesize',str(b-a),url,
                            '-o',str(path)],check=True)
        assert path.stat().st_size==b-a
        digest=hashlib.sha256(path.read_bytes()).hexdigest()
        assert entry['sha256']==digest
        print(i,flush=True)


if __name__=='__main__':
    fetch(json.loads((HERE/'ranges.json').read_bytes()))
