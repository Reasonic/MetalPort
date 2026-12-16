import subprocess,sys
from pathlib import Path
for tag,exe in [('stable',sys.executable),('isolated','.cache/round74/env/bin/python')]:
    with Path('outputs/round75/'+tag+'.log').open('w') as log:
        try:
            p=subprocess.run([exe,'-B','validation/round75/clock_probe.py'],stdout=log,stderr=log,timeout=12)
        except subprocess.TimeoutExpired:
            print('timeout',file=log)
        else:
            print('exit',p.returncode,file=log)
