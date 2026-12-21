"""Paper 1. Aggregate-only DHS preparation and registered main ML experiment.
Audit: python paper01_pipeline.py audit ARCHIVE --out outputs
Smoke: python paper01_pipeline.py smoke --out smoke_outputs
Main: python paper01_pipeline.py run ARCHIVE --out outputs --spec-confirmed
Run main only after prospective OSF specification and applicable ethics clearance.
No individual records, prediction vectors, or fitted models are exported.
"""
import argparse, io, json, warnings, time, zipfile, itertools
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, confusion_matrix
from sklearn.exceptions import ConvergenceWarning
from scipy.special import logit, expit
from scipy.optimize import brentq, minimize
from xgboost import XGBClassifier
import sklearn, xgboost, scipy, sys

SEEDS = [42,123,2026,3407,9876]
NUM = ['child_age','maternal_age','household_size','birth_order']
CAT = ['child_sex','maternal_education','residence','region','wealth','water','toilet','fever','diarrhoea']
FEATURES = NUM+CAT
PR=['hv001','hv002','hvidx','hv005','hv021','hv022','hv023','hv103','hv042','hc1','hc55','hc56','hc57','hc70','hc27','hc68','hv112','hv025','hv024','hv270','hv009','hv201','hv205','hv104','hv105']
KR=['v001','v002','v003','b16','b5','b4','b19','h11','h22','bord']
GRID={
 'LR':[{}],
 'EN':[dict(C=c,l1_ratio=r) for c,r in itertools.product([0.1,1,10],[0.25,0.75])],
 'RF':[dict(n_estimators=n,max_depth=d,min_samples_leaf=m,max_features=f) for n,d,m,f in [(200,4,10,'sqrt'),(200,8,5,'sqrt'),(200,None,10,'sqrt'),(400,4,5,0.7),(400,8,10,0.7),(400,None,20,0.7)]],
 'XGB':[dict(n_estimators=n,max_depth=d,learning_rate=l,subsample=s,colsample_bytree=c,reg_lambda=r) for n,d,l,s,c,r in [(150,2,.05,1.,1.,1.),(150,3,.05,.8,.8,5.),(250,2,.03,.8,.8,5.),(250,4,.03,.8,.8,10.),(150,4,.05,1.,.8,5.),(250,3,.05,.8,1.,10.)]]}

def read(z,code,cols):
    name=f'GH{code}8CFL.DTA'; matches=[x for x in z.namelist() if Path(x).name.upper()==name]
    if len(matches)!=1: raise ValueError(f'Expected one {name}')
    with pd.read_stata(io.BytesIO(z.read(matches[0])),iterator=True,convert_categoricals=False) as r:
        return r.read(columns=cols)

def prepare(archive):
    with zipfile.ZipFile(archive) as z:
        p=read(z,'PR',PR); k=read(z,'KR',KR)
    keys=['hv001','hv002','hvidx']; assert not p.duplicated(keys).any()
    mom=p[['hv001','hv002','hvidx','hv104','hv105']].rename(columns={'hvidx':'hv112','hv104':'mother_sex','hv105':'maternal_age'})
    p=p.merge(mom,on=['hv001','hv002','hv112'],how='left',validate='many_to_one')
    k=k[k.b5.eq(1)&k.b16.between(1,90)].rename(columns={'v001':'hv001','v002':'hv002','b16':'hvidx'})
    assert not k.duplicated(keys).any()
    p=p.merge(k,on=keys,how='left',validate='one_to_one')
    elig=p.hc1.between(6,59)&p.hv103.eq(1)
    valid=p.hv005.gt(0)&p.hv021.notna()&p.hv022.notna()
    masks={'anaemia':elig&valid&p.hv042.eq(1)&p.hc55.eq(0)&p.hc57.isin([1,2,3,4]),'stunting':elig&valid&p.hc70.between(-600,600)}
    outputs={}; audit=[]; missing=[]; flows=[]
    for outcome,mask in masks.items():
        q=p.loc[mask].copy()
        match=q.v003.notna(); conflict=match&((q.b4!=q.hc27)|((q.b19-q.hc1).abs()>1)|(q.v003!=q.hv112))
        # Inconsistent linked records, if any, are not used as predictors; retain child.
        q.loc[conflict,['h11','h22','bord']]=np.nan
        d=pd.DataFrame(index=q.index)
        d['child_age']=q.hc1; d['maternal_age']=q.maternal_age.where(q.mother_sex.eq(2)&q.maternal_age.between(10,94))
        d['household_size']=q.hv009.where(q.hv009.gt(0)); d['birth_order']=q.bord.where(q.bord.between(1,30))
        for dest,src,valid_codes in [('child_sex','hc27',[1,2]),('maternal_education','hc68',range(8)),('residence','hv025',[1,2]),('region','hv024',range(1,17)),('wealth','hv270',range(1,6)),('water','hv201',[10,11,12,13,14,20,21,30,31,32,40,41,42,43,51,61,62,71,72,96]),('toilet','hv205',[10,11,12,13,14,15,16,20,21,22,23,30,31,41,42,43,96]),('fever','h22',[0,1])]:
            d[dest]=q[src].where(q[src].isin(valid_codes)).astype(float)
        d['diarrhoea']=q.h11.map({0:0.,1:1.,2:1.})
        d['y']=(q.hc57.isin([1,2,3]) if outcome=='anaemia' else q.hc70.lt(-200)).astype(int)
        d['w']=q.hv005/1e6; d['psu']=q.hv021.astype(int); d['stratum']=q.hv022.astype(int)
        d=d.reset_index(drop=True); outputs[outcome]=d
        audit.append(dict(outcome=outcome,n=len(d),cases=int(d.y.sum()),noncases=int((1-d.y).sum()),unweighted_pct=100*d.y.mean(),weighted_pct=100*np.average(d.y,weights=d.w),clusters=d.psu.nunique(),strata=d.stratum.nunique(),kish_n=d.w.sum()**2/(d.w**2).sum(),kr_matched=int(match.sum()),kr_conflicts=int(conflict.sum()),maternal_age_available=int(d.maternal_age.notna().sum()),complete_cases=int(d[FEATURES].notna().all(axis=1).sum())))
        missing.extend(dict(outcome=outcome,feature=c,missing_n=int(d[c].isna().sum()),missing_pct=100*d[c].isna().mean()) for c in FEATURES)
        flows.append(dict(outcome=outcome,pr_total=len(p),age_de_facto=int(elig.sum()),selected_for_hb=int((elig&p.hv042.eq(1)).sum()),valid_design=int((elig&valid).sum()),final_n=len(d)))
    return outputs,pd.DataFrame(audit),pd.DataFrame(missing),pd.DataFrame(flows)

def splits(d,k,kind,seed):
    if kind=='individual':
        return list(StratifiedKFold(k,shuffle=True,random_state=seed).split(d,d.y))
    rng=np.random.default_rng(seed); fold=np.full(len(d),-1)
    for _,st in d.groupby('stratum',sort=True):
        ps=rng.permutation(np.unique(st.psu)); start=int(rng.integers(k))
        for j,psu in enumerate(ps): fold[st.index[st.psu.eq(psu)].to_numpy()]=(j+start)%k
    ans=[]
    for j in range(k):
        tr=np.flatnonzero(fold!=j); te=np.flatnonzero(fold==j)
        if not len(te) or d.iloc[te].y.nunique()!=2 or d.iloc[tr].y.nunique()!=2: raise ValueError('Fold lacks both classes')
        assert not set(d.iloc[tr].psu)&set(d.iloc[te].psu)
        ans.append((tr,te))
    return ans

def choose_k(d):
    if min(d.y.sum(),(1-d.y).sum())<100: raise ValueError('Outcome fails minimum event count')
    for k in [5,3]:
        try:
            for seed in SEEDS:
                for outer in ['individual','cluster']:
                    for j,(tr,te) in enumerate(splits(d,k,outer,seed)):
                        dd=d.iloc[tr].reset_index(drop=True)
                        for inner in ['individual','cluster']: splits(dd,k,inner,seed+j+1)
            return k
        except ValueError: continue
    raise ValueError('No feasible validation design')

def model(name,p,seed):
    if name=='LR': return LogisticRegression(penalty=None,solver='lbfgs',max_iter=5000)
    if name=='EN': return LogisticRegression(penalty='elasticnet',solver='saga',max_iter=10000,random_state=seed,**p)
    if name=='RF': return RandomForestClassifier(random_state=seed,n_jobs=1,**p)
    return XGBClassifier(objective='binary:logistic',eval_metric='logloss',tree_method='hist',random_state=seed,n_jobs=1,**p)

def fit_predict(train,test,name,p,seed,weighted,normalise):
    keep=[c for c in FEATURES if train[c].isna().mean()<=.4 and train[c].nunique(dropna=True)>1]
    num=[c for c in NUM if c in keep]; cat=[c for c in CAT if c in keep]
    prep=ColumnTransformer([('num',Pipeline([('imp',SimpleImputer(strategy='median')),('scale',StandardScaler())]),num),('cat',Pipeline([('imp',SimpleImputer(strategy='most_frequent')),('encode',OneHotEncoder(handle_unknown='infrequent_if_exist',min_frequency=10,drop='first',sparse_output=False))]),cat)])
    x=prep.fit_transform(train[keep]); xt=prep.transform(test[keep]); clf=model(name,p,seed)
    # Remove exact linear dependencies for unpenalised model, using training only.
    if name=='LR':
        from scipy.linalg import qr
        # Force intercept to remain by centering feature matrix before rank selection.
        _,r,pivot=qr(x-x.mean(axis=0),mode='economic',pivoting=True)
        diag=np.abs(np.diag(r)); rank=int((diag>max(x.shape)*np.finfo(float).eps*(diag.max() if len(diag) else 1.)).sum()); selected=np.sort(pivot[:rank]); x=x[:,selected]; xt=xt[:,selected]
    w=train.w.to_numpy(); kwargs={'sample_weight':w/w.mean() if normalise else w} if weighted else {}
    with warnings.catch_warnings(record=True) as warns:
        warnings.simplefilter('always',ConvergenceWarning); clf.fit(x,train.y,**kwargs)
    if any(issubclass(t.category,ConvergenceWarning) for t in warns): raise RuntimeError('Model did not converge')
    if name=='LR' and np.max(np.abs(clf.coef_))>30: raise RuntimeError('Unstable unpenalised LR coefficients (absolute value >30)')
    pred=clf.predict_proba(xt)[:,1]
    if not np.isfinite(pred).all(): raise RuntimeError('Non-finite predictions')
    return pred

def brier(y,p,w): return np.average((y-p)**2,weights=w)
def threshold(y,p,w):
    fpr,tpr,t=roc_curve(y,p,sample_weight=w,drop_intermediate=False); valid=np.isfinite(t); scores=tpr-fpr; best=np.max(scores[valid]); cand=t[valid&np.isclose(scores,best,rtol=0,atol=1e-12)]; return float(sorted(cand,key=lambda x:(abs(x-.5),x))[0])

def nested(d,k,outer,inner,name,weighted,seed,normalise=True,smoke=False):
    pred=np.full(len(d),np.nan); hard=np.zeros(len(d),int); logs=[]; t0=time.monotonic()
    for j,(tr,te) in enumerate(splits(d,k,outer,seed)):
        train=d.iloc[tr].reset_index(drop=True); test=d.iloc[te]; innerfold=splits(train,k,inner,seed+j+1); candidates=[]
        for ix,par in enumerate(GRID[name][:1] if smoke else GRID[name]):
            ip=np.full(len(train),np.nan)
            try:
                for a,b in innerfold: ip[b]=fit_predict(train.iloc[a],train.iloc[b],name,par,seed+j,weighted,normalise)
                score=brier(train.y.to_numpy(),ip,train.w.to_numpy()); candidates.append((score,ix,par,ip))
            except Exception as e: logs.append(dict(fold=j,candidate=ix,status='failed',error=str(e)))
        if not candidates: raise RuntimeError(f'All candidates failed in outer fold {j}: {logs}')
        last_error=None
        for score,ix,par,ip in sorted(candidates,key=lambda c:(c[0],c[1])):
            try:
                pp=fit_predict(train,test,name,par,seed+j,weighted,normalise); cut=threshold(train.y,ip,train.w); pred[te]=pp; hard[te]=(pp>=cut).astype(int)
                logs.append(dict(fold=j,candidate=ix,status='selected',parameters=json.dumps(par),inner_brier=score,threshold=cut)); break
            except Exception as e: last_error=e; logs.append(dict(fold=j,candidate=ix,status='refit_failed',error=str(e)))
        else: raise RuntimeError(f'All outer refits failed: {last_error}')
    assert np.isfinite(pred).all()
    return pred,hard,logs,time.monotonic()-t0

def metrics(y,p,h,w):
    w=np.asarray(w,float); y=np.asarray(y); p=np.asarray(p); h=np.asarray(h)
    tn,fp,fn,tp=confusion_matrix(y,h,labels=[0,1],sample_weight=w).ravel(); sens=tp/(tp+fn); spec=tn/(tn+fp)
    lp=logit(np.clip(p,1e-6,1-1e-6)); wn=w/w.sum(); ci=np.nan; cs=np.nan
    try:
        ci=brentq(lambda a:np.sum(wn*(expit(a+lp)-y)),-50,50)
        def obj(v):
            z=v[0]+v[1]*lp; return np.sum(wn*(np.logaddexp(0,z)-y*z))
        def grad(v):
            err=wn*(expit(v[0]+v[1]*lp)-y); return np.array([err.sum(),np.sum(err*lp)])
        if np.ptp(lp)>1e-10:
            opt=minimize(obj,[0.,1.],jac=grad,method='L-BFGS-B',options={'gtol':1e-9,'ftol':1e-12}); cs=float(opt.x[1]) if opt.success and np.max(np.abs(opt.x))<50 else np.nan
    except ValueError: pass
    return dict(auroc=roc_auc_score(y,p,sample_weight=w),brier=brier(y,p,w),auprc_ap=average_precision_score(y,p,sample_weight=w),sensitivity=sens,specificity=spec,balanced_accuracy=(sens+spec)/2,f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,calibration_intercept=ci,calibration_slope=cs)

def replicate_weights(d,rng):
    mult=np.ones(len(d));
    for _,st in d.groupby('stratum',sort=True):
        ps=np.unique(st.psu); n=len(ps)
        if n<2: continue # singleton contributes no between-PSU variance; disclose
        count=rng.multinomial(n-1,np.ones(n)/n)*n/(n-1)
        mult[st.index]=count[np.searchsorted(ps,st.psu)]
    return mult

def bootstrap(d,store,nboot):
    y=d.y.to_numpy(); w=d.w.to_numpy(); rng=np.random.default_rng(4242); rows=[]
    # main comparisons: each model has OOF prediction arrays for E1-8; same bootstrap multipliers across all.
    keys=list(store); contrasts=[('H1','E8','E6'),('H2','E4','E8'),('H3','E8','E7'),('common','C_cluster','C_individual')]
    arrays={(name,h,a,b,metric):[] for name in keys for h,a,b in contrasts if a in store[name] and b in store[name] for metric in ['auroc','brier']}
    pairs={(name,h,a,b): (store[name][a],store[name][b]) for name in keys for h,a,b in contrasts if a in store[name] and b in store[name]}
    for _ in range(nboot):
        mult=replicate_weights(d,rng)
        if min(np.sum(mult*y),np.sum(mult*(1-y)))==0: continue
        for (name,h,a,b),(aa,bb) in pairs.items():
            pa,wa=aa; pb,wb=bb; xa=mult*(w if wa else 1.); xb=mult*(w if wb else 1.)
            arrays[(name,h,a,b,'auroc')].append(roc_auc_score(y,pa,sample_weight=xa)-roc_auc_score(y,pb,sample_weight=xb))
            arrays[(name,h,a,b,'brier')].append(brier(y,pa,xa)-brier(y,pb,xb))
    for (name,h,a,b,metric),v in arrays.items():
        if not v: continue
        pa,wa=store[name][a]; pb,wb=store[name][b]; f=(lambda p,ww:roc_auc_score(y,p,sample_weight=ww)) if metric=='auroc' else (lambda p,ww:brier(y,p,ww)); point=f(pa,w if wa else np.ones(len(d)))-f(pb,w if wb else np.ones(len(d)))
        rows.append(dict(model=name,hypothesis=h,contrast=f'{a}-{b}',metric=metric,delta=point,lower=np.quantile(v,.025),upper=np.quantile(v,.975),successful_replicates=len(v)))
    return rows

def run(datasets,out,smoke=False):
    results=[]; logs=[]; cis=[]; failures=[]
    def save():
        for f,r in [('performance',results),('fit_log',logs),('contrasts',cis),('failures',failures)]: pd.DataFrame(r,columns=['outcome','variant','seed','model','outer','inner','weighted','error'] if f=='failures' and not r else None).to_csv(out/f'{f}.csv',index=False)
    for outcome,base in datasets.items():
        k=3 if smoke else choose_k(base)
        variants=[('primary',base,42,True)] if smoke else [('primary',base,42,True)]+[('seed_sensitivity',base,s,True) for s in SEEDS[1:]]+[('original_weights',base,42,False),('complete_case',base.dropna(subset=FEATURES).reset_index(drop=True),42,True)]
        for variant,d,seed,norm in variants:
            try: kk=k if variant!='complete_case' else choose_k(d)
            except ValueError as e: failures.append(dict(outcome=outcome,variant=variant,error=str(e))); save(); continue
            store={}
            for name in GRID:
                store[name]={}; cache={}
                for outer,inner,weighted in [('individual','individual',False),('individual','individual',True),('cluster','cluster',False),('cluster','cluster',True),('cluster','individual',True)]:
                    # common cluster-held-out comparisons use weighted training and weighted evaluation
                    try:
                        pp,hh,ll,sec=nested(d,kk,outer,inner,name,weighted,seed,norm,smoke)
                        for row in ll: logs.append(dict(outcome=outcome,variant=variant,seed=seed,model=name,outer=outer,inner=inner,weighted=weighted,**row))
                        if outer!=inner: configs=[('C_individual',True)]
                        else:
                            base_id=1+4*(outer=='cluster')+2*weighted; configs=[(f'E{base_id}',False),(f'E{base_id+1}',True)]
                            if outer=='cluster' and weighted: configs.append(('C_cluster',True))
                        for conf,ew in configs:
                            store[name][conf]=(pp,ew); ww=d.w.to_numpy() if ew else np.ones(len(d)); results.append(dict(outcome=outcome,variant=variant,seed=seed,folds=kk,model=name,configuration=conf,n=len(d),fit_seconds=sec,**metrics(d.y,pp,hh,ww)))
                    except Exception as e: failures.append(dict(outcome=outcome,variant=variant,seed=seed,model=name,outer=outer,inner=inner,weighted=weighted,error=str(e)))
                    save()
                print(outcome,variant,seed,name,'done',flush=True)
            if variant=='primary':
                for row in bootstrap(d,store,20 if smoke else 2000): cis.append(dict(outcome=outcome,**row))
                save()

def synthetic():
    rng=np.random.default_rng(42); n=480; d=pd.DataFrame({'psu':np.repeat(np.arange(48),10),'stratum':np.repeat(np.arange(4),120)})
    for c in NUM: d[c]=rng.integers(1,50,n).astype(float)
    for c in CAT: d[c]=rng.integers(0,3,n).astype(float)
    d['y']=rng.binomial(1,expit(-.4+.04*(d.child_age-25)+.3*(d.wealth==1)))
    d['w']=rng.uniform(.3,2,n); d.loc[::11,'maternal_age']=np.nan
    return {'synthetic':d}

def main():
    a=argparse.ArgumentParser(description=__doc__); a.add_argument('mode',choices=['audit','smoke','run']); a.add_argument('archive',nargs='?'); a.add_argument('--out',type=Path,default=Path('paper01_outputs')); a.add_argument('--spec-confirmed',action='store_true'); args=a.parse_args(); args.out.mkdir(parents=True,exist_ok=True)
    if args.mode=='run' and (args.out/'performance.csv').exists(): a.error('Choose a new output folder; existing performance.csv will not be overwritten')
    (args.out/'versions.json').write_text(json.dumps(dict(python=sys.version,pandas=pd.__version__,numpy=np.__version__,sklearn=sklearn.__version__,xgboost=xgboost.__version__,scipy=scipy.__version__),indent=2))
    if args.mode=='smoke': run(synthetic(),args.out,True); return
    if not args.archive: a.error('Archive required')
    if args.mode=='run' and not args.spec_confirmed: a.error('Confirm OSF update and applicable ethics requirements before fitting')
    data,summary,missing,flows=prepare(args.archive); summary.to_csv(args.out/'audit_summary.csv',index=False); missing.to_csv(args.out/'predictor_missingness.csv',index=False); flows.to_csv(args.out/'sample_flow.csv',index=False); print(summary.to_string(index=False)); print(missing.to_string(index=False))
    foldrows=[]
    for name,d in data.items():
        k=choose_k(d)
        for kind in ['individual','cluster']:
            for i,(tr,te) in enumerate(splits(d,k,kind,42)):
                foldrows.append(dict(outcome=name,design=kind,fold=i+1,n_test=len(te),cases=int(d.iloc[te].y.sum()),noncases=int((1-d.iloc[te].y).sum()),psu_overlap=len(set(d.iloc[tr].psu)&set(d.iloc[te].psu)),strata_test=d.iloc[te].stratum.nunique()))
    pd.DataFrame(foldrows).to_csv(args.out/'fold_feasibility.csv',index=False)
    if args.mode=='run': run(data,args.out)
if __name__=='__main__': main()
