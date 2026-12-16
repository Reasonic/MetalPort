"""Download only the pinned upstream Wan 2.2 TI2V 5B Diffusers files."""
import hashlib
import json
from pathlib import Path
import subprocess

HERE=Path(__file__).resolve().parent
BASE=HERE.parents[1]/'.cache/round51/wan'
LOCK=json.loads((HERE/'lock.json').read_bytes())


def verify(path,ref):
    assert path.stat().st_size==ref['size']
    if len(ref['digest'])==40:
        data=path.read_bytes()
        digest=hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()
    else:
        with path.open('rb') as f:
            digest=hashlib.file_digest(f,'sha256').hexdigest()
    assert digest==ref['digest'],path.name


if __name__=='__main__':
    for name,ref in sorted(LOCK['files'].items(),key=lambda item:item[1]['size']):
        path=BASE/name
        assert path.resolve().is_relative_to(BASE.resolve())
        if path.exists():
            verify(path,ref)
            continue
        path.parent.mkdir(parents=True,exist_ok=True)
        tmp=path.with_suffix(path.suffix+'.part')
        url='https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers/resolve/'+LOCK['revision']+'/'+name
        subprocess.run(['curl','--proto','=https','--retry','2','--connect-timeout','20','--speed-limit','16384',
                        '--speed-time','60','-fsSL','-C','-','-o',str(tmp),url],check=True)
        verify(tmp,ref)
        tmp.rename(path)
        print(name,ref['size'],flush=True)
