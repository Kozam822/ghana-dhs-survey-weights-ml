"""Paper 1 supplementary weight diagnostics and independent training/tuning factorial.
Local only for empirical records; exports aggregate tables, never row-level predictions.
"""
import argparse,json,hashlib,sys
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score
import paper01_pipeline as p
ARMS={'UU':(False,False),'UW':(False,True),'WU':(True,False),'WW':(True,True)}
METRICS=['auroc','brier','calibration_intercept','calibration_slope']
CONTRASTS={'training_at_weighted_tuning':{'WW':1,'UW':-1},'training_at_unweighted_tuning':{'WU':1,'UU':-1},'tuning_at_unweighted_training':{'UW':1,'UU':-1},'tuning_at_weighted_training':{'WW':1,'WU':-1},'interaction':{'WW':1,'WU':-1,'UW':-1,'UU':1}}
def dispersion(d):
    rows=[]
    for scope,g in [('all',d),*[(str(h),v) for h,v in d.groupby('stratum')]]:
        for cls,b in [('all',g),('event',g[g.y==1]),('non_event',g[g.y==0])]:
            if b.empty:continue
            # avoid exporting fine-grained statistics for very small cells
            if len(b)<10 or b.psu.nunique()<3:
                rows.append(dict(stratum=scope,outcome_class=cls,suppressed=True));continue
            w=b.w.to_numpy(); kish=w.sum()**2/np.dot(w,w)
            rows.append(dict(stratum=scope,outcome_class=cls,suppressed=False,n=len(w),psus=b.psu.nunique(),weight_mean=w.mean(),weight_cv=w.std(ddof=0)/w.mean(),q05=np.quantile(w,.05),median=np.median(w),q95=np.quantile(w,.95),kish_n=kish,kish_fraction=kish/len(w)))
    return rows

def fit(d,model,k,smoke):
    pred={a:np.full(len(d),np.nan) for a in ARMS}; logs=[]; cover=np.zeros(len(d),int)
    for j,(tr,te) in enumerate(p.splits(d,k,'cluster',42)):
        train=d.iloc[tr].reset_index(drop=True);test=d.iloc[te];cover[te]+=1
        assert not set(train.psu)&set(test.psu)
        inner=p.splits(train,k,'cluster',43+j)
        for fw in (False,True):
            candidates=[]
            for ix,par in enumerate(p.GRID[model][:2] if smoke else p.GRID[model]):
                try:
                    ip=np.full(len(train),np.nan);cov=np.zeros(len(train),int)
                    for a,b in inner:
                        assert not set(train.iloc[a].psu)&set(train.iloc[b].psu)
                        ip[b]=p.fit_predict(train.iloc[a],train.iloc[b],model,par,42+j,fw,True);cov[b]+=1
                    assert (cov==1).all() and np.isfinite(ip).all()
                    candidates.append((ix,par,ip))
                except Exception as exc: logs.append(dict(fold=j,training_weight=fw,candidate=ix,status='inner_failed',detail=type(exc).__name__))
            cache={}
            for tw in (False,True):
                arm=next(a for a,v in ARMS.items() if v==(fw,tw)); w=train.w.to_numpy() if tw else np.ones(len(train))
                ranked=sorted(candidates,key=lambda c:(p.brier(train.y.to_numpy(),c[2],w),c[0]))
                for ix,par,ip in ranked:
                    try:
                        if ix not in cache:cache[ix]=p.fit_predict(train,test,model,par,42+j,fw,True)
                        # Preserve the registered raw-model selection feasibility check;
                        # only the candidate ranking changes with tuning weights.
                        p.threshold(train.y,ip,train.w)
                        pred[arm][te]=cache[ix]
                    except Exception as exc:
                        logs.append(dict(fold=j,arm=arm,candidate=ix,status='refit_failed',detail=type(exc).__name__));continue
                    logs.append(dict(fold=j,arm=arm,training_weight=fw,tuning_weight=tw,candidate=ix,status='selected',tuning_brier=p.brier(train.y.to_numpy(),ip,w),outer_psu_overlap=0));break
                else:raise RuntimeError(f'No successful candidate, {model} {arm} {j}')
    assert (cover==1).all() and all(np.isfinite(v).all() for v in pred.values())
    return pred,logs

def intervals(d,pred,point,nboot):
    y=d.y.to_numpy();w=d.w.to_numpy();rng=np.random.default_rng(4242)
    store={(c,m):[] for c in CONTRASTS for m in ('auroc','brier')}
    for _ in range(nboot):
        ww=w*p.replicate_weights(d,rng)
        if min(np.dot(ww,y),np.dot(ww,1-y))<=0:continue
        scores={a:{'auroc':roc_auc_score(y,v,sample_weight=ww),'brier':p.brier(y,v,ww)} for a,v in pred.items()}
        for (c,m),vals in store.items():vals.append(sum(coef*scores[a][m] for a,coef in CONTRASTS[c].items()))
    assert all(len(v)>0 for v in store.values())
    return [dict(contrast=c,metric=m,delta=sum(coef*point[a][m] for a,coef in CONTRASTS[c].items()),lower=np.quantile(v,.025),upper=np.quantile(v,.975),successful_replicates=len(v),interval_type='conditional_fixed_predictions_pointwise') for (c,m),v in store.items()]

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--archive',type=Path);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--smoke',action='store_true');ap.add_argument('--ethics-confirmed',action='store_true');ap.add_argument('--dhs-environment-confirmed',action='store_true');ap.add_argument('--weights-only',action='store_true');ap.add_argument('--models',nargs='+',choices=list(p.GRID),default=list(p.GRID));a=ap.parse_args()
    if not a.smoke and not (a.archive and a.ethics_confirmed and a.dhs_environment_confirmed):ap.error('Actual data require archive and confirmed applicable ethics and data-use conditions.')
    if a.out.exists() and any(a.out.iterdir()):ap.error('Use a fresh output directory.')
    a.out.mkdir(parents=True,exist_ok=True)
    if a.smoke:datasets=p.synthetic();base=None
    else:
        datasets,summary,missing,flow=p.prepare(a.archive)
        base=pd.read_csv(Path(__file__).parents[1]/'evidence'/'registered_primary_performance.csv')
        for o,d in datasets.items():assert (len(d),int(d.y.sum()))=={'anaemia':(4395,2367),'stunting':(4422,860)}[o] and d.psu.nunique()==615 and d.stratum.nunique()==32
        summary.to_csv(a.out/'sample_audit.csv',index=False)
    rows=[];logs=[];iv=[];checks=[];fails=[];weights=[]
    for o,d in datasets.items():
        weights.extend(dict(outcome=o,**r) for r in dispersion(d))
    pd.DataFrame(weights).to_csv(a.out/'weight_distribution.csv',index=False)
    if not a.weights_only:
        for o,d in datasets.items():
            for model in a.models:
                key=dict(outcome=o,model=model)
                try:
                    pred,ll=fit(d,model,3 if a.smoke else 5,a.smoke);logs.extend(dict(**key,**r) for r in ll)
                    point={arm:{m:s[m] for m in METRICS} for arm,v in pred.items() for s in [p.metrics(d.y,v,v>=.5,d.w)]}
                    assert all(np.isfinite(list(s.values())).all() for s in point.values())
                    if base is not None:
                        for arm,conf in [('UW','E6'),('WW','E8')]:
                            b=base[(base.outcome==o)&(base.model==model)&(base.configuration==conf)&(base.variant=='primary')&(base.seed==42)];assert len(b)==1
                            for m in METRICS:
                                delta=point[arm][m]-float(b.iloc[0][m]);checks.append(dict(**key,arm=arm,metric=m,difference=delta,passed=bool(np.isfinite(delta) and abs(delta)<1e-7)))
                        assert all(r['passed'] for r in checks if r['outcome']==o and r['model']==model),'Registered baseline mismatch'
                    ci=intervals(d,pred,point,30 if a.smoke else 2000)
                    rows.extend(dict(**key,arm=arm,n=len(d),**s) for arm,s in point.items());iv.extend(dict(**key,**r) for r in ci)
                    print(o,model,'complete',flush=True)
                except Exception as exc:fails.append(dict(**key,error=type(exc).__name__,detail=str(exc)));print(o,model,'FAILED',str(exc),flush=True)
                for name,data in [('performance',rows),('fold_log',logs),('paired_conditional_intervals',iv),('baseline_checks',checks),('failures',fails)]:pd.DataFrame(data,columns=['outcome','model','error','detail'] if name=='failures' and not data else None).to_csv(a.out/(name+'.csv'),index=False)
    (a.out/'status.json').write_text(json.dumps(dict(synthetic=a.smoke,weights_only=a.weights_only,performance_rows=len(rows),interval_rows=len(iv),baseline_checks=len(checks),failed_tasks=len(fails),python=sys.version,pipeline_sha256=hashlib.sha256(Path(p.__file__).read_bytes()).hexdigest()),indent=2))
    if fails:raise SystemExit(1)
if __name__=='__main__':main()
