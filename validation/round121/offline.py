#!/usr/bin/env python3
"""Local Triton toolchain for validation. No network, volumes, or model tensor inputs."""
import hashlib
import io
from pathlib import Path
import subprocess
import sys
import tarfile

ROOT=Path(__file__).resolve().parents[2]
IMAGE='python@sha256:ef56ae98435cc40d8a27020b0b32a9941515acd5840f0fba34858bb34dd362d1'
SHA='61413522a48add32302353fdbaaf92daaaab06f6b5e3229940d21b5207f47579'


def main():
    wheel,=(ROOT/'.cache/round118/linux').glob('triton-3.5.1-*.whl')
    if hashlib.sha256(wheel.read_bytes()).hexdigest()!=SHA:
        raise ValueError('Incorrect wheel')
    aot=sys.argv[1:]==['--export']
    here=Path(__file__).parent
    files=[ROOT/'metalport/compiler/triton_export.py',wheel]
    if aot:
        files.extend([here/'export.py',here/'callers/triton121.py'])
    stream=io.BytesIO()
    with tarfile.open(fileobj=stream,mode='w') as archive:
        for item in files:
            archive.add(item,arcname=item.name)
        if not aot:
            payload=sys.stdin.buffer.read()
            entry=tarfile.TarInfo('request')
            entry.size=len(payload)
            archive.addfile(entry,io.BytesIO(payload))
    cmd=('cd /tmp; tar --no-same-owner -xf -; '
         'python -m pip install --no-index --no-deps --no-cache-dir -q *.whl >&2; ')
    cmd+= 'python export.py' if aot else 'python triton_export.py < request'
    subprocess.run(['docker','run','--rm','--network','none','--pull','never',
                    '--platform','linux/amd64','--cap-drop=ALL','--security-opt=no-new-privileges',
                    '-i',IMAGE,'sh','-ec',cmd],input=stream.getvalue(),check=True,timeout=110)


if __name__=='__main__':
    main()
