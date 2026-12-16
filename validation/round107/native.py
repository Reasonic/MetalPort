"""Check native events and the allocator on the current wheel with a deadline."""
import json
import subprocess
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]


def main(mode):
    import metalport
    expected=ROOT/'.cache/round107/unpacked' if mode.startswith('wheel-') else ROOT
    assert Path(metalport.__file__).resolve().parent==expected/'metalport'
    sys.path.append(str(ROOT))
    from validation.round98.queues import run
    result=run(mode.split('-')[-1])
    assert result['exact'] and result['both'] and result['copies']==10
    (ROOT/f'outputs/round107/native-{mode}.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    if len(sys.argv)==2:
        subprocess.run([sys.executable,'-B',__file__,sys.argv[1],'worker'],check=True,timeout=50)
    else:
        main(sys.argv[1])
