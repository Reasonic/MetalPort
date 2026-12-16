"""Extract a pinned public example and construct a distinct bounded program."""
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[2]
DIR = ROOT/'.cache/round26/cases'
OUT = ROOT/'outputs/round26'
PIN = '48bbaa10c3fff96df0c436260fdd30fa50d5f7bd98e8780224d3f509b2431531'
BOUNDED = """import cupy as arrays
product = arrays.RawKernel('''
extern "C" __global__ void product(const float *a, const float *b, float *out, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) { out[i] = a[i] * b[i]; }
}
''', 'product')
"""


def build():
    source=DIR.parent/'kernel.rst'
    assert hashlib.sha256(source.read_bytes()).hexdigest()==PIN
    lines=source.read_text().splitlines()[193:204]
    assert all(line.startswith(('   >>> ','   ... ')) for line in lines)
    DIR.mkdir(exist_ok=True)
    (DIR/'published.py').write_text('import cupy as cp\n'+'\n'.join(line[7:] for line in lines)+'\n')
    (DIR/'bounded.py').write_text(BOUNDED)


if __name__=='__main__':
    from metalport.compat import prepare
    build()
    report=prepare(DIR)
    assert len({x['file'] for x in report['findings'] if x['kind']=='review'})==2
    print(report['review_count'])
    (OUT/'before.json').write_text(json.dumps(report,indent=2)+'\n')
