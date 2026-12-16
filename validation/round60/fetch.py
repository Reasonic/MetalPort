"""Download only the pinned upstream FLUX.2 Klein Diffusers files."""
import hashlib
import json
from pathlib import Path
import subprocess

HERE=Path(__file__).resolve().parent
BASE=HERE.parents[1]/'.cache/round60/flux'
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


def fetch(base,text):
    for name,ref in sorted(LOCK['files'].items(),key=lambda item:item[1]['size']):
        if name.startswith(('tokenizer/','text_encoder/'))!=text:
            continue
        path=base/name
        assert path.resolve().is_relative_to(base.resolve())
        if path.exists():
            verify(path,ref)
            continue
        path.parent.mkdir(parents=True,exist_ok=True)
        tmp=path.with_suffix(path.suffix+'.part')
        url='https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/resolve/'+LOCK['revision']+'/'+name
        subprocess.run(['curl','--proto','=https','--retry','2','--connect-timeout','20','--speed-limit','16384',
                        '--speed-time','60','-fsSL','-C','-','-o',str(tmp),url],check=True)
        verify(tmp,ref)
        tmp.rename(path)
        print(name,ref['size'],flush=True)


if __name__=='__main__':
    from tempfile import TemporaryDirectory
    from shutil import disk_usage
    import sys
    # Keep the text weights only for the lifetime of their single CPU process.
    out=HERE.parents[1]/'outputs/round60'
    if not (out/'text.json').exists():
        assert disk_usage(BASE.parent).free>20*1024**3
        with TemporaryDirectory(dir=BASE.parent) as tmp:
            fetch(Path(tmp),True)
            subprocess.run([sys.executable,'-B',str(HERE/'text60.py'),tmp],check=True)
    assert disk_usage(BASE.parent).free>20*1024**3
    fetch(BASE,False)
