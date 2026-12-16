"""Exercise the same BF16 controls as round 114, plus two new prompt pairs."""
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round115'
# The previous probe imports its sibling measurement module by name.
sys.path.insert(0,str(ROOT/'validation/round114'))
import generate as probe

PROMPTS={
    'story':[[1925,264,2797,3729,279,9759,32405,75289,304,279],
             [12522,5193,264,882,1052,572,264,2632,6303,11958]],
    'facts':[[785,7772,17951,389,279,11580,9237,374,279],
             [32,9334,702,3040,11067,323,264,21495,702]]
}


if __name__=='__main__':
    mode=sys.argv[1]
    for name in ('original',*PROMPTS):
        for diag in (False,True):
            result=probe.run(mode,diag,prompts=PROMPTS.get(name))
            stem='probe' if diag else 'qwen'
            (OUT/f'{stem}-{name}-{mode}.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
