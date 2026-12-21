"""Check release integrity and recompute aggregate contrasts without DHS data."""
from pathlib import Path
import hashlib, csv, math
root = Path(__file__).resolve().parent
if not __debug__:
    raise RuntimeError('Enable assertions')
for entry in (root/'SHA256SUMS').read_text().splitlines():
    digest, file = entry.split('  ',1)
    assert hashlib.sha256((root/file).read_bytes()).hexdigest() == digest, file

def read(name,n):
    with (root/'evidence'/(name+'.csv')).open() as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==n,name
    return rows
p={(r['outcome'],r['model'],r['configuration']):r for r in read('registered_primary_performance',80)}
assert len(p)==80
seen=set()
for r in read('contrasts',64):
    o,m,k=r['outcome'],r['model'],r['metric']
    a,b=r['contrast'].split('-')
    seen.add((o,m,k,a,b))
    assert math.isclose(float(p[o,m,a][k])-float(p[o,m,b][k]),float(r['delta']),abs_tol=1e-10)
    assert float(r['lower'])<=float(r['upper']) and int(r['successful_replicates'])==2000
assert len(seen)==64
for r in read('refit_reconstructed_ratios',16):
    assert int(r['n'])==100
    assert math.isclose(float(r['sd_refit'])/float(r['sd_fixed']),float(r['ratio']),rel_tol=1e-8)
for name,n in [('recalibration',32),('factorial',32),('missingness_nonresponse',80),('geographical_validation',48)]:
    for r in read(name+'_performance',n):
        assert int(r['n'])>0 and all(0<=float(r[k])<=1 for k in ['auroc','brier'])
print('Checksums, 64 point contrasts, 16 variability ratios and 192 supplementary metric rows passed.')
