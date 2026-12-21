"""Synthetic checks only. Run from the repository root, without Python -O."""
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
env = dict(os.environ, PYTHONPATH=str(ROOT/'code'), PYTHONDONTWRITEBYTECODE='1',
           OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
env.pop('PYTHONOPTIMIZE',None)
if not __debug__:
    raise RuntimeError('Enable assertions')
def run(script,*args):
    subprocess.run([sys.executable,script,*args],check=True,cwd=ROOT,env=env)
def count(path):
    with path.open() as f:
        return len(list(csv.DictReader(f)))
for script in sorted((ROOT/'tests').glob('*.py')):
    run(script)
with tempfile.TemporaryDirectory() as temp:
    base = Path(temp)
    run('code/paper01_pipeline.py','smoke','--out',base/'primary')
    for file,n in [('performance',40),('contrasts',32),('failures',0)]:
        assert count(base/'primary'/(file+'.csv'))==n,file
    run('code/simulate_recalibration.py','--reps','2','--out',base/'sim')
    assert count(base/'sim/replicates.csv')==48 and count(base/'sim/failures.csv')==0
    for stage,n in [('phase1_5',16),('phase8',16),('phase8_supplementary',16),
                    ('factorial_supplementary',16),('missingness_nonresponse',40),
                    ('geographical_validation',24)]:
        out=base/stage
        run('code/run_'+stage+'.py','--smoke','--out',out)
        s=json.loads((out/'status.json').read_text())
        assert s['synthetic'] and s['failed_tasks']==0 and count(out/'performance.csv')==n,stage
        if stage not in ('phase1_5','phase8'):
            assert s['complete'] and s['local_gate_pass'] and s['expected_rows']==s['actual_rows'],stage
print('All synthetic checks passed. No DHS files read.')
