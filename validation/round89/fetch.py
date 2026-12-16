"""Download only pinned files. Check Git blob IDs or LFS SHA-256 before use."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[2]
DEST=ROOT/'.cache/round89'
OUT=ROOT/'outputs/round89'
REV='286be7ce72277246578a3e3cc2487e95ddae5bcf'
URL='https://huggingface.co/hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_t2v/resolve/'+REV+'/'


def fetch(stage):
    metadata=json.loads((ROOT/'.cache/round83/full.json').read_bytes())
    assert metadata['sha']==REV
    files={}
    for entry in metadata['siblings']:
        name=entry['rfilename']
        part=name.split('/')[0]
        group=('vae' if part=='vae' else 'text') if name.endswith('.safetensors') else 'config'
        if group!=stage or part in ('.gitattributes','README.md') or name.startswith('transformer/diffusion'):
            continue
        assert not name.startswith('/') and '..' not in name and all(c.isalnum() or c in '_./-' for c in name)
        path=DEST/name
        path.parent.mkdir(parents=True,exist_ok=True)
        size=entry['size']
        assert size<=5_000_000_000
        if not path.exists() or path.stat().st_size<size:
            assert shutil.disk_usage(DEST).free>size+11*1024**3
            print('fetch',name,size,flush=True)
            subprocess.run(['curl','-fsSL','--retry','3','--max-time','900','--max-filesize',str(max(16384,size)),
                            '--continue-at','-','-o',str(path),URL+name],check=True)
        assert path.stat().st_size==size
        with path.open('rb') as f:
            sha=hashlib.file_digest(f,'sha256').hexdigest()
        if 'lfs' in entry:
            assert sha==entry['lfs']['sha256']
        else:
            assert hashlib.sha1(f'blob {size}\0'.encode()+path.read_bytes()).hexdigest()==entry['blobId']
        files[name]=dict(size=size,sha256=sha)
    assert files and stage in ('config','text','vae')
    (OUT/(stage+'-files.json')).write_text(json.dumps(files,indent=2)+'\n')


if __name__=='__main__':
    for stage in sys.argv[1:]:
        fetch(stage)
