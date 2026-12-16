"""Fetch only the pinned node, ComfyUI and two checkpoints into a private cache."""
from pathlib import Path
import hashlib
import json
import subprocess
import tarfile

HERE=Path(__file__).resolve().parent
BASE=HERE.parents[1]/'.cache/round47'


def fetch():
    for name,info in json.loads((HERE/'lock.json').read_bytes()).items():
        path=BASE/name
        assert path.resolve().is_relative_to(BASE.resolve())
        path.parent.mkdir(parents=True,exist_ok=True)
        if not path.exists():
            part=path.with_suffix(path.suffix+'.part')
            subprocess.run(['curl','--proto','=https','-fsSL','--retry','2','-o',str(part),info['url']],check=True)
            assert hashlib.sha256(part.read_bytes()).hexdigest()==info['sha256']
            part.rename(path)
        assert hashlib.sha256(path.read_bytes()).hexdigest()==info['sha256']
        if name.endswith('.tar.gz'):
            dest=BASE/name.split('.')[0]
            if dest.exists():
                continue
            with tarfile.open(path) as archive:
                entries=archive.getmembers()
                folder=entries[0].name.split('/')[0]
                assert all(m.name.split('/')[0]==folder for m in entries)
                archive.extractall(BASE,filter='data')
                (BASE/folder).rename(dest)


if __name__=='__main__':
    fetch()
