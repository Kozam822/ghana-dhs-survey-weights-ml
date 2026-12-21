"""Extension of V5's synthetic two-stage SRSWOR experiment, without DHS data.
200 independent simulated source/target populations; calibration uses PSU-disjoint OOF source predictions.
"""
import os
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[v]='1'
import argparse
from pathlib import Path
import numpy as np,pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from recalibration import ARMS,arms_for_fit,fit_cal
PAIRS=[('B','A'),('C','A'),('D','A'),('E','A'),('F','B'),('C','B'),('D','B'),('D','E'),('D','F')]

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--reps',type=int,default=200);ap.add_argument('--start',type=int,default=0);ap.add_argument('--stop',type=int);a=ap.parse_args();a.stop=a.reps if a.stop is None else a.stop;assert 0<=a.start<a.stop<=a.reps;a.out.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(20261216);h=np.repeat(np.arange(4),24*40);psu=np.repeat(np.arange(96),40);alloc=np.array([4,8,12,16]);pi=(alloc[h]/24)*.5
    def population():
        x=rng.normal(.35*h,1);u=rng.normal(0,.5,96)[psu];y=rng.binomial(1,expit(-1.4+.55*h+.75*x+u));return x,y
    rows=[];failures=[];solver_logs=[]
    for r in range(a.stop):
        x,y=population();xt,yt=population();sel=[]
        for s,n in enumerate(alloc):
            for q in rng.choice(np.arange(s*24,(s+1)*24),size=n,replace=False):sel.extend(rng.choice(np.arange(q*40,(q+1)*40),20,replace=False))
        sel=np.array(sel);v=rng.random(len(sel))
        if r<a.start:continue
        # A separate RNG for folds preserves the original V5 population and sample draws.
        for response in ('complete','outcome_dependent'):
            rho=np.ones(len(sel)) if response=='complete' else expit(2-.7*y[sel]-.25*x[sel]);ix=sel[v<rho];yy=y[ix];ww=1/pi[ix]
            frng=np.random.default_rng(np.random.SeedSequence([2841,r]));fold=np.full(len(ix),-1)
            for s in range(4):
                groups=frng.permutation(np.unique(psu[ix][h[ix]==s]));start=int(frng.integers(5))
                for j,q in enumerate(groups):fold[psu[ix]==q]=(start+j)%5
            assert min(fold)>=0
            for predictors in ('stratum_included','stratum_omitted'):
                try:
                    def mat(z,hh):return np.column_stack([z,np.eye(4)[hh][:,1:]]) if predictors=='stratum_included' else z[:,None]
                    X=mat(x[ix],h[ix]);T=mat(xt,h)
                    for weighted in (False,True):
                        w=ww if weighted else np.ones(len(ix));ip=np.full(len(ix),np.nan)
                        def fit(X,y,w):return LogisticRegression(C=1e6,solver='lbfgs',max_iter=500,tol=1e-8).fit(X,y,sample_weight=w/w.mean())
                        for j in range(5):
                            tr=fold!=j;te=~tr;assert tr.any() and te.any() and not set(psu[ix][tr])&set(psu[ix][te]);ip[te]=fit(X[tr],yy[tr],w[tr]).predict_proba(X[te])[:,1]
                        raw=fit(X,yy,w).predict_proba(T)[:,1];assert np.isfinite(ip).all()
                        fit_audit={}
                        arms,pars=arms_for_fit(weighted,yy,ip,raw,ww,active_arms=ARMS,audit=fit_audit)
                        for arm,p in arms.items():
                            eval_audit={}
                            c=fit_cal(yt,p,np.ones(len(yt)),False)[0];s=fit_cal(yt,p,np.ones(len(yt)),True,audit=eval_audit)[1]
                            solver_logs.append(dict(replicate=r,response=response,predictors=predictors,arm=arm,fit_solver=fit_audit[arm]['solver'],fit_fallback=fit_audit[arm]['fallback_used'],fit_negative_slope=fit_audit[arm]['negative_slope'],evaluation_solver=eval_audit['solver'],evaluation_fallback=eval_audit['fallback_used'],evaluation_negative_slope=bool(s<0)))
                            rows.append(dict(replicate=r,response=response,predictors=predictors,arm=arm,n=len(ix),brier=np.mean((yt-p)**2),auroc=roc_auc_score(yt,p),calibration_intercept=c,calibration_slope=s,absolute_intercept=abs(c),absolute_slope_error=abs(s-1)))
                except Exception as exc:failures.append(dict(replicate=r,response=response,predictors=predictors,error=type(exc).__name__,detail=str(exc)))
    pd.DataFrame(solver_logs).to_csv(a.out/'solver_audit.csv',index=False)
    df=pd.DataFrame(rows);df.to_csv(a.out/'replicates.csv',index=False);pd.DataFrame(failures,columns=['replicate','response','predictors','error','detail']).to_csv(a.out/'failures.csv',index=False)
    assert not failures and len(df)==(a.stop-a.start)*4*6 and not df.duplicated(['replicate','response','predictors','arm']).any()
    mets=['brier','auroc','absolute_intercept','absolute_slope_error'];summary=[]
    for (resp,pr),g in df.groupby(['response','predictors']):
        for a1,a0 in PAIRS:
            for m in mets:
                z=g.pivot(index='replicate',columns='arm',values=m);d=z[a1]-z[a0];se=d.std(ddof=1)/np.sqrt(len(d));summary.append(dict(response=resp,predictors=pr,contrast=f'{a1}-{a0}',metric=m,replicates=len(d),delta=d.mean(),mcse=se,mc_lower=d.mean()-1.96*se,mc_upper=d.mean()+1.96*se,fraction_lower=(d<0).mean()))
    pd.DataFrame(summary).to_csv(a.out/'paired_summary.csv',index=False)
    df.groupby(['response','predictors','arm'])[mets].mean().reset_index().to_csv(a.out/'arm_means.csv',index=False)
    print(f'{len(df)} target-performance rows; {len(failures)} failed scenarios')
if __name__=='__main__':main()
