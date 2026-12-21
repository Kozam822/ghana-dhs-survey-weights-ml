"""Synthetic controls only. Run from project root: PYTHONPATH=code python tests/test_geographical_controls.py"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
import run_geographical_validation as g

def reject(fn):
    try:fn()
    except RuntimeError:return
    raise AssertionError('Expected stop')

d=g.synthetic()['synthetic']
plan,logs=g.preflight(d,3,4)
assert len(logs)==7 and all(r['outer_psu_overlap']==0 for r in logs)
assert all(r['outer_region_overlap']==0 for r in logs if r['validation']=='loro')
assert all(np.array_equal(d.region.iloc[te].unique(),[heldout]) for tr,te,inn,heldout,po,ro in plan['loro'])
bad=d.copy();bad.loc[0,'region']=2
reject(lambda:g.preflight(bad,3,4))
bad=d.copy();bad.loc[0,'region']=np.nan
reject(lambda:g.preflight(bad,3,4))
# Identical prediction for fixed training set when held-out outcomes or recorded
# region labels change (they should never participate in the no-region fit).
tr,te,inner,*_=plan['loro'][0]
train=g.hide_region(d.iloc[tr].reset_index(drop=True))
test=g.hide_region(d.iloc[te])
test_changed=test.copy();test_changed['y']=1-test_changed.y
key=dict(outcome='synthetic',model='LR',scheme='loro_no_region',arm='U')
for weighted in (False,True):
    p1,l1,c1=g.fit_fold(train,test,inner,'LR',weighted,0,True,[],key)
    p2,l2,c2=g.fit_fold(train,test_changed,inner,'LR',weighted,0,True,[],key)
    assert np.array_equal(p1,p2) and l1==l2 and c1==c2
    permuted=d.copy();permuted.region=5-permuted.region
    masked=g.hide_region(permuted)
    assert masked.equals(g.hide_region(d))
# Region suppression test, exact pair-mass weighting.
assert g.region_safe(d)
q=d.copy();q.loc[q.region==1,'y']=0
assert not g.region_safe(q)
assert all(row['suppressed'] and 'n' not in row for row in g.regional_audit(q,False))
assert all(row['suppressed'] and 'auroc' not in row for row in g.regional_performance(q,np.full(len(q),.5),False))
pr=np.linspace(0,1,len(d))
vals=[];masses=[]
for _,r in d.groupby('region'):
    y=r.y.to_numpy();w=r.w.to_numpy()
    masses.append(np.dot(y,w)*np.dot(1-y,w))
    vals.append(roc_auc_score(y,pr[r.index],sample_weight=w))
assert np.isclose(g.within_region_auc(d,pr),np.average(vals,weights=masses))
# Paired contrast keys, sign convention, interaction equality.
probs={(s,a):np.clip(pr+.02*(a=='W')+.01*g.SCHEMES.index(s),.001,.999) for s in g.SCHEMES for a in g.ARMS}
point={k:g.arm_metrics(d,v) for k,v in probs.items()}
iv=g.intervals(d,probs,point,12)
assert len(iv)==16 and all(r['successful_replicates']==12 for r in iv)
for r in iv:
    assert np.isclose(r['delta'],sum(v*point[k][r['metric']] for k,v in g.coefficients()[r['contrast']].items()))
    assert r['lower']<=r['upper']
print('PASS: geographical split/coverage, nesting rejection, held-out outcome invariance, region masking, suppression, within-region AUC, paired intervals')
