"""Ghana-only Phase 8. Run on authorised host, with actual governance confirmations.
Preserves original nested candidate selection; calibration never uses outer outcomes.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import argparse,json,sys,hashlib,time
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score
import paper01_pipeline as p
from recalibration import PAPER1_ARMS as ARMS,arms_for_fit
PAIRS=[('B','A'),('C','A'),('D','A'),('C','B'),('D','B'),('D','C')]
METRICS=['auroc','brier','calibration_intercept','calibration_slope']
def fit_all(d,name,k,smoke):
    result={a:np.full(len(d),np.nan) for a in ARMS}; logs=[]
    coverage=np.zeros(len(d),int)
    for j,(tr,te) in enumerate(p.splits(d,k,'cluster',42)):
        train=d.iloc[tr].reset_index(drop=True); test=d.iloc[te];coverage[te]+=1
        assert not set(train.psu)&set(test.psu)
        inner=p.splits(train,k,'cluster',43+j)
        for fw in (False,True):
            candidates=[]
            for ix,par in enumerate(p.GRID[name][:1] if smoke else p.GRID[name]):
                try:
                    ip=np.full(len(train),np.nan); cov=np.zeros(len(train),int)
                    for a,b in inner:
                        assert not set(train.iloc[a].psu)&set(train.iloc[b].psu)
                        ip[b]=p.fit_predict(train.iloc[a],train.iloc[b],name,par,42+j,fw,True);cov[b]+=1
                    assert (cov==1).all() and np.isfinite(ip).all()
                    candidates.append((p.brier(train.y,ip,train.w),ix,par,ip))
                except Exception as e:logs.append(dict(fold=j,weighted=fw,candidate=ix,status='inner_failed',detail=type(e).__name__))
            for loss,ix,par,ip in sorted(candidates,key=lambda c:(c[0],c[1])):
                try:
                    pp=p.fit_predict(train,test,name,par,42+j,fw,True)
                    # Original primary pipeline also checks threshold feasibility.
                    p.threshold(train.y,ip,train.w)
                except Exception as e:logs.append(dict(fold=j,weighted=fw,candidate=ix,status='refit_failed',detail=type(e).__name__));continue
                break
            else:raise RuntimeError(f'No successful candidate {name}, fold {j}, weights {fw}')
            # Failure of calibration must not change the selected raw model.
            audit={}
            values,params=arms_for_fit(fw,train.y,ip,pp,train.w,audit=audit)
            for arm,pr in values.items():
                result[arm][te]=pr;logs.append(dict(fold=j,weighted=fw,candidate=ix,status='selected',arm=arm,inner_brier=loss,intercept=params[arm][0],slope=params[arm][1],outer_psu_overlap=0,inner_coverage_ok=True,**audit[arm]))
    assert (coverage==1).all() and all(np.isfinite(v).all() for v in result.values())
    return result,logs

def metrics(d,store):
    return {a:{m:v[m] for m in METRICS} for a,pr in store.items() for v in [p.metrics(d.y,pr,pr>=.5,d.w)]}

def boot(d,store,point,nboot):
    rng=np.random.default_rng(4242); y=d.y.to_numpy(); w=d.w.to_numpy(); val={(a,b,m):[] for a,b in PAIRS for m in ('auroc','brier')}
    for i in range(nboot):
        ww=w*p.replicate_weights(d,rng)
        if min(np.dot(ww,y),np.dot(ww,1-y))<=0:continue
        sc={a:{'auroc':roc_auc_score(y,pr,sample_weight=ww),'brier':p.brier(y,pr,ww)} for a,pr in store.items()}
        for (a,b,m),v in val.items():v.append(sc[a][m]-sc[b][m])
    return [dict(contrast=f'{a}-{b}',metric=m,delta=point[a][m]-point[b][m],lower=np.quantile(v,.025),upper=np.quantile(v,.975),successful_replicates=len(v),interval_type='conditional_fixed_predictions_pointwise') for (a,b,m),v in val.items() if v]

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--archive',type=Path);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--smoke',action='store_true');ap.add_argument('--ethics-confirmed',action='store_true');ap.add_argument('--dhs-environment-confirmed',action='store_true');ap.add_argument('--models',nargs='+',choices=list(p.GRID),default=list(p.GRID));ap.add_argument('--baseline',type=Path,default=Path(__file__).parents[1]/'evidence'/'registered_primary_performance.csv');a=ap.parse_args()
    if not a.smoke and not(a.archive and a.ethics_confirmed and a.dhs_environment_confirmed):ap.error('Actual data require archive and both confirmed governance flags')
    if a.out.exists() and any(a.out.iterdir()):ap.error('Output must be new/empty')
    a.out.mkdir(parents=True,exist_ok=True)
    if a.smoke: datasets=p.synthetic();base=None
    else:
        base=pd.read_csv(a.baseline);datasets,summary,missing,flow=p.prepare(a.archive)
        expected={'anaemia':(4395,2367),'stunting':(4422,860)}
        for o,d in datasets.items():assert (len(d),int(d.y.sum()))==expected[o] and d.psu.nunique()==615 and d.stratum.nunique()==32
        summary.to_csv(a.out/'sample_audit.csv',index=False)
    rows=[];intervals=[];logs=[];checks=[];fail=[]
    for o,d in datasets.items():
        for name in a.models:
            key=dict(outcome=o,model=name);t=time.monotonic()
            try:
                store,ll=fit_all(d,name,3 if a.smoke else 5,a.smoke);logs.extend(dict(**key,**q) for q in ll);point=metrics(d,store)
                if not a.smoke:
                    for arm,conf in [('A','E6'),('B','E8')]:
                        rr=base[(base.outcome==o)&(base.model==name)&(base.configuration==conf)&(base.variant=='primary')&(base.seed==42)]
                        assert len(rr)==1
                        for m in METRICS:
                            diff=point[arm][m]-float(rr.iloc[0][m]);ok=bool(np.isfinite(diff) and abs(diff)<1e-7);checks.append(dict(**key,arm=arm,metric=m,difference=diff,passed=ok))
                    if not all(q['passed'] for q in checks if q['outcome']==o and q['model']==name):raise RuntimeError('Raw baseline mismatch; investigate before interpreting recalibration')
                assert all(np.isfinite(list(sc.values())).all() for sc in point.values())
                iv=boot(d,store,point,30 if a.smoke else 2000);assert len(iv)==len(PAIRS)*2
                rows.extend(dict(**key,arm=arm,n=len(d),**sc) for arm,sc in point.items());intervals.extend(dict(**key,**q) for q in iv)
                print(o,name,'complete',round(time.monotonic()-t,1),'s',flush=True)
            except Exception as exc:fail.append(dict(**key,error=type(exc).__name__,detail=str(exc)));print(o,name,'FAILED',str(exc),flush=True)
            for fn,rr in [('performance',rows),('paired_conditional_intervals',intervals),('fold_log',logs),('baseline_checks',checks),('failures',fail)]:pd.DataFrame(rr if rr else [],columns=['outcome','model','error','detail'] if fn=='failures' and not rr else None).to_csv(a.out/(fn+'.csv'),index=False)
    (a.out/'status.json').write_text(json.dumps(dict(synthetic=a.smoke,models=a.models,completed_rows=len(rows),interval_rows=len(intervals),failed_tasks=len(fail),python=sys.version,registered_pipeline_sha256=hashlib.sha256(Path(p.__file__).read_bytes()).hexdigest(),conditional_intervals=True,active_arms=list(ARMS),fallback_folds=sum(bool(q.get('fallback_used')) for q in logs),negative_slope_folds=sum(bool(q.get('negative_slope')) for q in logs)),indent=2))
    if fail:raise SystemExit(1)
if __name__=='__main__':main()
