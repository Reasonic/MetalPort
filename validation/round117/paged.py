"""Exercise both paged paths sharing the dense shader."""
import json
from pathlib import Path
import sys
from validation.round104.measure import run as decode
from validation.round114.measure import run as prefill


if __name__=='__main__':
    mode,op=sys.argv[1:]
    folder=Path(__file__).resolve().parents[2]/'outputs/round117'
    report={'decode':decode,'prefill':prefill}[op](mode)
    (folder/f'{op}-{mode}.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
