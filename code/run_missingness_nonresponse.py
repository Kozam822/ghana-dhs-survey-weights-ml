"""V6.5 supplementary Phase 6/7. Aggregate-only, no changes to registered pipeline."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[key]='1'
import argparse, hashlib, json, platform, sys, time, warnings, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import scipy, sklearn, xgboost
from scipy.linalg import qr
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import roc_auc_score
import paper01_pipeline as p

ROOT=Path(__file__).resolve().parents[1]
PIPE='6ef897553523e9f873374ffd2080a951d554d598ddd12143823ec27a14800be8'
ARCHIVE='815579675318237e4aa68642ab0e5d44958d1be01dbd34f904922734f7eb1998'
LABEL='post_registration_supplementary_missingness_nonresponse_linux_v6_5'
PINS={'numpy':'2.3.5','pandas':'2.2.3','scipy':'1.17.0','scikit-learn':'1.8.0','xgboost':'3.1.3'}
METRICS=('auroc','brier','calibration_intercept','calibration_slope')
VARIANTS=('base','indicators','no_KR')
ARMS=('U','W')
FLOORS=(.05,.10)
EXPECTED={'anaemia':(4395,2367,3868),'stunting':(4422,860,3893)}
RESP_NUM=['age','household_size']; RESP_CAT=['sex','residence','region','wealth']
TOL=1e-7
def require(ok,msg):
    if not ok: raise RuntimeError(msg)
def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def versions():return {'numpy':np.__version__,'pandas':pd.__version__,'scipy':scipy.__version__,'scikit-learn':sklearn.__version__,'xgboost':xgboost.__version__}
def good(x):return bool(np.isfinite(x) and abs(x)<TOL)
def kish(w):return float(np.sum(w)**2/np.dot(w,w))
def safe_stat(x):
    x=np.asarray(x,float);return dict(min=float(x.min()),p01=float(np.quantile(x,.01)),p05=float(np.quantile(x,.05)),median=float(np.median(x)),p95=float(np.quantile(x,.95)),p99=float(np.quantile(x,.99)),max=float(x.max()))
def same(x,y):return np.array_equal(np.asarray(x),np.asarray(y),equal_nan=True)

def reconstruct(raw,datasets):
    """Preserve registered outcome preparation; independently build response frame from PR only."""
    require(not raw.duplicated(['hv001','hv002','hvidx']).any(),'PR duplicate keys')
    age=raw.hc1.between(6,59); de_facto=raw.hv103.eq(1)
    selected=raw.hv042.eq(1); design=raw.hv005.gt(0)&raw.hv021.notna()&raw.hv022.notna()
    eligible=age&de_facto&selected
    counts={'age_de_facto':int((age&de_facto).sum()),'selected_age_de_facto':int(eligible.sum()),
            'selected_age_de_facto_valid_design':int((eligible&design).sum()),'published_final_eligible':4518,
            'published_preliminary_eligible':4522,
            'selected_hc1_missing_invalid_roster_age_1_4':int((selected&de_facto&~raw.hc1.between(0,59)&raw.hv105.between(1,4)).sum()),
            'selected_hc1_missing_invalid_roster_age_0':int((selected&de_facto&~raw.hc1.between(0,59)&raw.hv105.eq(0)).sum())}
    frame=eligible&design
    # hv042 identifies the biomarker subsample in the study's PR data. For
    # stunting verify all originally measured children lie within this frame.
    observed={'anaemia':age&de_facto&design&selected&raw.hc55.eq(0)&raw.hc57.isin([1,2,3,4]),
              'stunting':age&de_facto&design&raw.hc70.between(-600,600)}
    out={}; checks=[]
    for o,b in datasets.items():
        mask=observed[o]
        outside=int((mask&~frame).sum())
        z=raw.loc[frame].copy()
        r=mask.loc[frame].to_numpy(bool)
        f=pd.DataFrame({'age':z.hc1,'household_size':z.hv009.where(z.hv009.gt(0)),
                        'sex':z.hv104.where(z.hv104.isin([1,2])),
                        'residence':z.hv025.where(z.hv025.isin([1,2])),
                        'region':z.hv024.where(z.hv024.between(1,16)),
                        'wealth':z.hv270.where(z.hv270.between(1,5)),
                        'w':z.hv005/1e6,'psu':z.hv021.astype(int),'stratum':z.hv022.astype(int),'observed':r}).reset_index(drop=True)
        y=(z.hc57.isin([1,2,3]) if o=='anaemia' else z.hc70.lt(-200)).to_numpy(int)
        # match additional measured feature fields, order and design against unchanged p.prepare
        checks_ok=all(same(b[k],arr) for k,arr in [('y',y[r]),('w',f.w[r]),('psu',f.psu[r]),('stratum',f.stratum[r]),('child_age',f.age[r]),('household_size',f.household_size[r]),('region',f.region[r]),('residence',f.residence[r]),('wealth',f.wealth[r]),('child_sex',z.hc27.where(z.hc27.isin([1,2])).to_numpy()[r])])
        frames_only=len(set(f.psu)-set(b.psu)); measured_only=len(set(b.psu)-set(f.psu))
        single_stratum=bool(f.groupby('psu').stratum.nunique().max()==1)
        rec=dict(outcome=o,**counts,eligible_n=len(f),measured_n=int(r.sum()),unavailable_n=int((~r).sum()),
                 unweighted_availability_pct=100*r.mean(),weighted_availability_pct=100*np.average(r,weights=f.w),frame_psus=f.psu.nunique(),frame_strata=f.stratum.nunique(),
                 measured_sample_alignment_pass=bool(checks_ok),registered_measured_n=len(b),measured_outside_frame=outside,frame_only_psu_n=frames_only,measured_only_psu_n=measured_only,psu_single_stratum=single_stratum,final_report_frame_match=counts['selected_age_de_facto']==4518,
                 design_exclusions=counts['selected_age_de_facto']-len(f))
        # National aggregates only; reason-specific tiny cells not exported separately.
        if o=='anaemia':
            rec['hb_result_zero_n']=int(z.hc55.eq(0).sum())
        checks.append(rec);out[o]=f
    return out,pd.DataFrame(checks)

def synthetic():
    rng=np.random.default_rng(651042)
    b=p.synthetic()['synthetic'].copy()
    b['child_age']=rng.integers(6,60,len(b)).astype(float)
    b['birth_order']=rng.integers(1,8,len(b)).astype(float)
    b.loc[::7,['birth_order','fever','diarrhoea']]=np.nan
    f=pd.DataFrame({'age':b.child_age,'household_size':b.household_size,'sex':b.child_sex,'residence':b.residence,'region':b.region,'wealth':b.wealth,'w':b.w,'psu':b.psu,'stratum':b.stratum})
    pr=1/(1+np.exp(-(.9+.035*(f.age-25)-.5*(f.wealth==1))))
    f['observed']=rng.random(len(f))<pr
    d=b.loc[f.observed].reset_index(drop=True)
    require(set(d.psu)==set(f.psu),'Synthetic frame alignment')
    return {'synthetic':d},{'synthetic':f},pd.DataFrame([dict(outcome='synthetic',eligible_n=len(f),measured_n=len(d),unavailable_n=len(f)-len(d),measured_sample_alignment_pass=True)])

def subgroup_availability(o,f):
    rows=[];g=f.assign(age_band=pd.cut(f.age,[5,11,23,35,47,59],labels=['6-11','12-23','24-35','36-47','48-59']))
    # Suppress whole breakdown if any nonzero numerator or complement is small,
    # not just one cell (avoid within-table subtraction). Disclosure review remains required.
    for col in ['age_band','sex','residence','region','wealth','household_size_band']:
        if col=='household_size_band':g[col]=pd.cut(g.household_size,[0,3,6,np.inf],labels=['1-3','4-6','7+'])
        groups=list(g.groupby(g[col].astype(str),sort=True,dropna=False))
        def safe(q):
            return len(q)>=10 and q.psu.nunique()>=3 and all(len(x)==0 or (len(x)>=10 and x.psu.nunique()>=3) for x in (q[q.observed],q[~q.observed]))
        if not all(safe(q) for _,q in groups):
            rows.append(dict(outcome=o,variable=col,group='all_groups_suppressed',suppressed=True));continue
        for val,q in groups:
            rows.append(dict(outcome=o,variable=col,group=val,suppressed=False,n=len(q),measured_n=int(q.observed.sum()),unavailable_n=int((~q.observed).sum()),weighted_availability_pct=100*np.average(q.observed,weights=q.w),unweighted_availability_pct=100*q.observed.mean()))
    return rows

def prep_transform(train,test,num,cat):
    prep=ColumnTransformer([('num',Pipeline([('imp',SimpleImputer(strategy='median')),('scale',StandardScaler())]),num),('cat',Pipeline([('imp',SimpleImputer(strategy='most_frequent')),('encode',OneHotEncoder(handle_unknown='infrequent_if_exist',min_frequency=10,drop='first',sparse_output=False))]),cat)])
    return prep.fit_transform(train[num+cat]),prep.transform(test[num+cat])

def fit_predict(train,test,name,par,seed,weighted,variant):
    # Exact registered preprocessing for base; only feature restriction or
    # training-selected indicators differ. Never change original globals.
    feats=[c for c in p.FEATURES if variant!='no_KR' or c not in ['birth_order','fever','diarrhoea']]
    keep=[c for c in feats if train[c].isna().mean()<=.4 and train[c].nunique(dropna=True)>1]
    num=[c for c in p.NUM if c in keep]; cat=[c for c in p.CAT if c in keep]
    # p.fit_predict passes train[keep]; num+cat order is exactly same.
    x,xt=prep_transform(train,test,num,cat)
    ind=[c for c in keep if 0<train[c].isna().sum()<len(train)] if variant=='indicators' else []
    if ind:x=np.column_stack([x,train[ind].isna().to_numpy(float)]);xt=np.column_stack([xt,test[ind].isna().to_numpy(float)])
    before=x.shape[1]
    if name=='LR':
        _,r,pivot=qr(x-x.mean(axis=0),mode='economic',pivoting=True)
        diag=np.abs(np.diag(r));rank=int((diag>max(x.shape)*np.finfo(float).eps*(diag.max() if len(diag) else 1.)).sum());sel=np.sort(pivot[:rank]);x=x[:,sel];xt=xt[:,sel]
    clf=p.model(name,par,seed);w=train.w.to_numpy();kwargs={'sample_weight':w/w.mean()} if weighted else {}
    with warnings.catch_warnings(record=True) as warns:
        warnings.simplefilter('always',ConvergenceWarning);clf.fit(x,train.y,**kwargs)
    require(not any(issubclass(t.category,ConvergenceWarning) for t in warns),'ConvergenceWarning')
    if name=='LR':require(np.max(np.abs(clf.coef_))<=30,'Unstable LR')
    prob=clf.predict_proba(xt)[:,1];require(np.isfinite(prob).all() and ((prob>=0)&(prob<=1)).all(),'Invalid probabilities')
    return prob,dict(retained_predictors=len(keep),missing_indicators=len(ind),encoded_dimensions=before,model_dimensions=x.shape[1])

def fit_variant(d,outer,model,weighted,variant,k,smoke,log,key):
    pred=np.full(len(d),np.nan);cover=np.zeros(len(d),int)
    for j,(tr,te) in enumerate(outer):
        train=d.iloc[tr].reset_index(drop=True);test=d.iloc[te];overlap=len(set(train.psu)&set(test.psu));require(overlap==0,'Outer overlap')
        inner=p.splits(train,k,'cluster',43+j);candidates=[]
        for ix,par in enumerate(p.GRID[model][:1] if smoke else p.GRID[model]):
            try:
                ip=np.full(len(train),np.nan);cnt=np.zeros(len(train),int)
                for a,b in inner:
                    require(not set(train.iloc[a].psu)&set(train.iloc[b].psu),'Inner overlap')
                    ip[b],_=fit_predict(train.iloc[a],train.iloc[b],model,par,42+j,weighted,variant);cnt[b]+=1
                require((cnt==1).all() and np.isfinite(ip).all(),'Inner coverage')
                candidates.append((p.brier(train.y.to_numpy(),ip,train.w.to_numpy()),ix,par,ip))
            except Exception as exc:log.append(dict(**key,fold=j,candidate=ix,status='inner_failed',error_type=type(exc).__name__))
        for score,ix,par,ip in sorted(candidates,key=lambda t:(t[0],t[1])):
            try:
                pp,dim=fit_predict(train,test,model,par,42+j,weighted,variant)
                p.threshold(train.y,ip,train.w)
            except Exception as exc:log.append(dict(**key,fold=j,candidate=ix,status='refit_failed',error_type=type(exc).__name__));continue
            pred[te]=pp;cover[te]+=1
            log.append(dict(**key,fold=j,candidate=ix,status='selected',inner_brier=score,outer_psu_overlap=overlap,inner_coverage_ok=True,**dim));break
        else:raise RuntimeError('No successful candidate')
    require((cover==1).all() and np.isfinite(pred).all(),'Outer coverage')
    return pred

def response_weights(o,d,f,outer):
    require(len(d)==int(f.observed.sum()) and same(d.psu,f.loc[f.observed,'psu']),'Response alignment')
    pred=np.full(len(f),np.nan);coverage=np.zeros(len(f),int);logs=[]
    for j,(_,te) in enumerate(outer):
        testpsu=set(d.iloc[te].psu)
        tef=f.psu.isin(testpsu).to_numpy();trf=~tef
        train=f.loc[trf];test=f.loc[tef];require(len(test)>0 and train.observed.nunique()==2,'Response train lacks both classes')
        require(not set(train.psu)&set(test.psu),'Response PSU overlap')
        # Constant or all-missing features dropped in response training only.
        nums=[c for c in RESP_NUM if train[c].nunique(dropna=True)>1];cats=[c for c in RESP_CAT if train[c].nunique(dropna=True)>1]
        x,xt=prep_transform(train,test,nums,cats)
        clf=LogisticRegression(C=1.,penalty='l2',solver='lbfgs',max_iter=5000)
        with warnings.catch_warnings(record=True) as ws:
            warnings.simplefilter('always',ConvergenceWarning);clf.fit(x,train.observed,sample_weight=train.w/train.w.mean())
        require(not any(issubclass(w.category,ConvergenceWarning) for w in ws),'Response convergence')
        pred[tef]=clf.predict_proba(xt)[:,1];coverage[tef]+=1
        logs.append(dict(outcome=o,fold=j,train_psus=train.psu.nunique(),test_psus=test.psu.nunique(),outer_psu_overlap=0,model_dimensions=x.shape[1]))
    require((coverage==1).all() and np.isfinite(pred).all() and ((pred>0)&(pred<=1)).all(),'Response coverage or invalid probabilities')
    r=f.observed.to_numpy();pr=pred[r];w=d.w.to_numpy();weights={'design':w}
    metrics=dict(outcome=o,eligible_n=len(f),weighted_availability_pct=100*np.average(r,weights=f.w),
                 oof_weighted_response_brier=p.brier(r.astype(int),pred,f.w),oof_weighted_response_auroc=roc_auc_score(r,pred,sample_weight=f.w),
                 weighted_mean_predicted_availability_pct=100*np.average(pred,weights=f.w))
    metrics.update({'prob_'+k:v for k,v in safe_stat(pred).items()})
    diag=[]
    for floor in FLOORS:
        name=f'floor_{int(100*floor):02d}';adj=w/np.maximum(pr,floor);weights[name]=adj
        rec=dict(outcome=o,evaluation=name,measured_n=len(d),floor=floor,clipped_n=int((pr<floor).sum()),kish_n=kish(adj),design_kish_n=kish(w),weighted_outcome_pct=100*np.average(d.y,weights=adj))
        rec.update({'multiplier_'+k:v for k,v in safe_stat(adj/w).items()});rec.update({'weight_'+k:v for k,v in safe_stat(adj).items()});diag.append(rec)
    return weights,metrics,diag,logs

def reference(args,env):
    path=args.factorial_dir;st=json.loads((path/'status.json').read_text());e=json.loads((path/'environment.json').read_text())
    require(st.get('analysis_type')=='post_registration_supplementary_factorial_linux_v6_4' and st.get('complete') is True and st.get('synthetic') is False and st.get('local_gate_pass') is True and st.get('failed_tasks')==0,'V6.4 reference incomplete')
    for key in ['python','platform','versions','registered_pipeline_sha256','archive_sha256']:require(e[key]==env[key],'Reference environment/hash mismatch')
    require(e['registered_reference_sha256']==sha(ROOT/'evidence'/'registered_primary_performance.csv'),'Registered reference hash mismatch')
    for name in ['status.json','environment.json','performance.csv','fold_log.csv']:env.setdefault('factorial_reference_sha256',{})[name]=sha(path/name)
    perf=pd.read_csv(path/'performance.csv');fold=pd.read_csv(path/'fold_log.csv').query("status=='selected'")
    require(len(perf)==32 and len(fold)==160,'V6.4 reference row count')
    return perf,fold
def one(df,**f):
    for k,v in f.items():df=df[df[k]==v]
    require(len(df)==1,'Reference key missing or duplicate');return df.iloc[0]

def arm_metrics(d,prob,w):
    vals=p.metrics(d.y,prob,prob>=.5,w)
    require(all(np.isfinite(vals[k]) for k in ('auroc','brier','calibration_intercept')),'Invalid required probability metric')
    # Slope may be undefined in the original solver; report explicitly, not silently switch.
    return {**{k:float(vals[k]) for k in METRICS},'calibration_slope_defined':bool(np.isfinite(vals['calibration_slope']))}
def coefficients():
    # entries are variant, arm, evaluation; all pairwise differences matched predictions/records
    def key(v,a,e='design'):return (v,a,e)
    cons={}
    for v in VARIANTS:cons['training_'+v]={key(v,'W'):1,key(v,'U'):-1}
    for v in VARIANTS[1:]:
        for a in ARMS:cons[v+'_minus_base_'+a]={key(v,a):1,key('base',a):-1}
        cons['training_change_'+v]={key(v,'W'):1,key(v,'U'):-1,key('base','W'):-1,key('base','U'):1}
    for e in ['floor_05','floor_10']:
        cons['training_'+e]={key('base','W',e):1,key('base','U',e):-1}
        cons['training_change_'+e]={key('base','W',e):1,key('base','U',e):-1,key('base','W'):-1,key('base','U'):1}
    return cons
def intervals(d,probs,weights,point,nboot):
    combos=list(point);cs=coefficients();y=d.y.to_numpy();rng=np.random.default_rng(4242)
    store={(c,m):[] for c in cs for m in ['brier','auroc']}
    for _ in range(nboot):
        mult=p.replicate_weights(d,rng);ww={e:w*mult for e,w in weights.items()}
        if any(min(np.dot(w,y),np.dot(w,1-y))<=0 for w in ww.values()):continue
        score={a:{'brier':p.brier(y,probs[a[:2]],ww[a[2]]),'auroc':roc_auc_score(y,probs[a[:2]],sample_weight=ww[a[2]])} for a in combos}
        for (c,m),v in store.items():v.append(sum(coef*score[a][m] for a,coef in cs[c].items()))
    require(all(len(v)==nboot for v in store.values()),'Incomplete conditional bootstrap draws')
    return [dict(contrast=c,metric=m,delta=sum(coef*point[a][m] for a,coef in cs[c].items()),lower=float(np.quantile(v,.025)),upper=float(np.quantile(v,.975)),successful_replicates=len(v),interval_type='conditional_fixed_predictions_and_response_weights_pointwise') for (c,m),v in store.items()]

def run(args,datasets,frames,ref,env):
    k,nboot=(3,30) if args.smoke else (5,2000)
    out=args.out; tables={name:[] for name in ['performance','paired_conditional_intervals','fold_log','baseline_checks','factorial_metric_checks','factorial_candidate_checks','smoke_original_prediction_checks','response_model','response_weight_diagnostics','response_fold_log','failures']}
    heads={'performance':['outcome','model','variant','arm','evaluation','n',*METRICS],
           'paired_conditional_intervals':['outcome','model','contrast','metric','delta','lower','upper','successful_replicates'],
           'fold_log':['outcome','model','variant','arm','fold','candidate','status'],
           'baseline_checks':['outcome','model','arm','metric','registered','supplementary','difference','passed'],
           'factorial_metric_checks':['outcome','model','arm','metric','factorial','supplementary','difference','passed'],
           'factorial_candidate_checks':['outcome','model','arm','fold','factorial_candidate','supplementary_candidate','inner_brier_difference','passed'],
           'smoke_original_prediction_checks':['outcome','model','arm','max_abs_difference','passed'],
           'response_model':['outcome','eligible_n'],'response_weight_diagnostics':['outcome','evaluation'],'response_fold_log':['outcome','fold','outer_psu_overlap'],
           'failures':['outcome','model','stage','error_type']}
    tasks=len(datasets)*len(p.GRID)
    expected={'performance':tasks*10,'paired_conditional_intervals':tasks*26,'selected_fold_rows':tasks*6*k,
              'baseline_checks':0 if args.smoke else tasks*8,'factorial_metric_checks':0 if args.smoke else tasks*8,'factorial_candidate_checks':0 if args.smoke else tasks*2*k,
              'smoke_original_prediction_checks':tasks*2 if args.smoke else 0,'response_model':len(datasets),'response_weight_diagnostics':len(datasets)*2,'response_fold_log':len(datasets)*k}
    def save(final=False):
        for name,rows in tables.items():
            pd.DataFrame(rows,columns=None if rows else heads[name]).assign(analysis_type=env['analysis_type']).to_csv(out/(name+'.csv'),index=False)
        actual={key:(sum(r.get('status')=='selected' for r in tables['fold_log']) if key=='selected_fold_rows' else len(tables[key])) for key in expected}
        passes={name:sum(r.get('passed') is True for r in tables[name]) for name in ['baseline_checks','factorial_metric_checks','factorial_candidate_checks','smoke_original_prediction_checks']}
        gate=all(passes[name]==expected[name] for name in ['factorial_metric_checks','factorial_candidate_checks','smoke_original_prediction_checks'])
        status=dict(analysis_type=env['analysis_type'],synthetic=args.smoke,final=final,complete=bool(final and actual==expected and gate and not tables['failures']),models=list(p.GRID),
                    expected_rows=expected,actual_rows=actual,failed_tasks=len(tables['failures']),passed_checks=passes,local_gate_pass=gate,
                    registered_all_pass=None if args.smoke else passes['baseline_checks']==expected['baseline_checks'],registered_gate='not_applicable_smoke' if args.smoke else 'archival_diagnostic_only; strict runner unchanged',
                    candidate_failure_records=sum(r.get('status')!='selected' for r in tables['fold_log']),
                    undefined_calibration_slopes=sum(not r['calibration_slope_defined'] for r in tables['performance']),conditional_intervals=True,pipeline_sha256=PIPE)
        (out/'status.json').write_text(json.dumps(status,indent=2)+'\n');return status
    save()
    base=None if args.smoke else pd.read_csv(ROOT/'evidence'/'registered_primary_performance.csv')
    for o,d in datasets.items():
        frame=frames[o]
        try:
            outer=p.splits(d,k,'cluster',42)
            weights,resp,diag,rlog=response_weights(o,d,frame,outer)
            tables['response_model'].append(resp);tables['response_weight_diagnostics'].extend(diag);tables['response_fold_log'].extend(rlog);save()
        except Exception as exc:
            tables['failures'].append(dict(outcome=o,model='response',stage='response_model',error_type=type(exc).__name__));print(o,'response FAILED',type(exc).__name__,flush=True);save();continue
        for model in p.GRID:
            print(o,model,'starting missingness + nonresponse',flush=True);start=time.monotonic();stage='fit';probs={};point={};taskrows=[]
            try:
                for v in VARIANTS:
                    for a in ARMS:
                        key=dict(outcome=o,model=model,variant=v,arm=a)
                        pred=fit_variant(d,outer,model,a=='W',v,k,args.smoke,tables['fold_log'],key);probs[v,a]=pred
                        evals=list(weights) if v=='base' else ['design']
                        for e in evals:
                            vals=arm_metrics(d,pred,weights[e]);point[v,a,e]=vals
                            taskrows.append(dict(**key,evaluation=e,n=len(d),**vals))
                        if v!='base':continue
                        stage='baseline_gate'
                        if args.smoke:
                            orig,_,_,_=p.nested(d,k,'cluster','cluster',model,a=='W',42,True,True)
                            diff=float(np.max(np.abs(orig-pred)));ok=good(diff)
                            tables['smoke_original_prediction_checks'].append(dict(outcome=o,model=model,arm=a,max_abs_difference=diff,passed=ok));require(ok,'Original smoke baseline predictions differ')
                        else:
                            conf='E6' if a=='U' else 'E8';fa='UW' if a=='U' else 'WW'
                            r=one(base,outcome=o,model=model,configuration=conf,variant='primary',seed=42)
                            rp=one(ref[0],outcome=o,model=model,arm=fa)
                            require(int(r.n)==int(rp.n)==len(d),'Baseline size mismatch')
                            local_ok=True
                            for metric in METRICS:
                                val=point[v,a,'design'][metric];diff=val-float(r[metric]);ok=good(diff)
                                tables['baseline_checks'].append(dict(outcome=o,model=model,arm=a,metric=metric,registered=float(r[metric]),supplementary=val,difference=diff,passed=ok))
                                diff=val-float(rp[metric]);ok=good(diff);local_ok &= ok
                                tables['factorial_metric_checks'].append(dict(outcome=o,model=model,arm=a,metric=metric,factorial=float(rp[metric]),supplementary=val,difference=diff,passed=ok))
                            sel=[r for r in tables['fold_log'] if all(r.get(k)==vv for k,vv in key.items()) and r.get('status')=='selected']
                            require(len(sel)==k,'Baseline selected-fold count')
                            for r in sel:
                                q=one(ref[1],outcome=o,model=model,arm=fa,fold=r['fold']);diff=float(r['inner_brier']-q.tuning_brier)
                                ok=bool(r['candidate']==q.candidate and good(diff) and q.outer_psu_overlap==0);local_ok &= ok
                                tables['factorial_candidate_checks'].append(dict(outcome=o,model=model,arm=a,fold=r['fold'],factorial_candidate=int(q.candidate),supplementary_candidate=r['candidate'],inner_brier_difference=diff,passed=ok))
                            require(local_ok,'V6.4 metric or candidate gate failed')
                        stage='fit'
                stage='conditional_bootstrap';iv=intervals(d,probs,weights,point,nboot)
                require(len(iv)==26,'Wrong contrast row count')
                tables['performance'].extend(taskrows);tables['paired_conditional_intervals'].extend(dict(outcome=o,model=model,**v) for v in iv)
                print(o,model,'complete',round(time.monotonic()-start,1),'s',flush=True)
            except Exception as exc:
                tables['failures'].append(dict(outcome=o,model=model,stage=stage,error_type=type(exc).__name__));print(o,model,'FAILED',stage,type(exc).__name__,flush=True)
            save()
    st=save(True);print(json.dumps(st,indent=2),flush=True);return 0 if st['complete'] else 1

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--archive',type=Path);a.add_argument('--out',type=Path,required=True);a.add_argument('--factorial-dir',type=Path,default=ROOT/'Ghana_Factorial_Supplementary_Linux_V64')
    mode=a.add_mutually_exclusive_group();mode.add_argument('--smoke',action='store_true');mode.add_argument('--audit-only',action='store_true')
    a.add_argument('--smoke-dir',type=Path,default=ROOT/'smoke_v65_missingness_nonresponse');a.add_argument('--audit-dir',type=Path,default=ROOT/'Ghana_Missingness_Nonresponse_Audit_V65')
    a.add_argument('--amendment-recorded',action='store_true');a.add_argument('--ethics-confirmed',action='store_true');a.add_argument('--dhs-environment-confirmed',action='store_true')
    args=a.parse_args()
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):a.error('Use a fresh output directory')
    if args.smoke and args.archive:a.error('Smoke cannot accept archive')
    if not args.smoke:
        if not(args.archive and args.amendment_recorded and args.ethics_confirmed and args.dhs_environment_confirmed):a.error('Actual data require all confirmed governance/amendment conditions and archive')
        if sys.platform!='linux' or sys.version_info[:3]!=(3,13,5) or versions()!=PINS:a.error('Actual data require exact existing Linux Python/package pins')
    require(sha(p.__file__)==PIPE,'Registered pipeline hash mismatch')
    env=dict(analysis_type='synthetic_smoke_missingness_nonresponse_v6_5' if args.smoke else LABEL,python=sys.version,platform=platform.platform(),versions=versions(),registered_pipeline_sha256=PIPE,
             runner_sha256=sha(__file__),amendment_recorded=args.amendment_recorded,ethics_confirmed=args.ethics_confirmed,dhs_environment_confirmed=args.dhs_environment_confirmed,tolerance=TOL)
    args.out.mkdir(parents=True,exist_ok=True)
    try:
        ref=None
        if args.smoke:d,frames,audit=synthetic()
        else:
            env['archive_sha256']=sha(args.archive);require(env['archive_sha256']==ARCHIVE,'DHS archive hash mismatch')
            env['amendment_sha256']=sha(ROOT/'MISSINGNESS_NONRESPONSE_V6_5_AMENDMENT.md')
            d,sample,missing,flows=p.prepare(args.archive);sample.to_csv(args.out/'sample_audit.csv',index=False);missing.to_csv(args.out/'predictor_missingness.csv',index=False)
            for o,b in d.items():require((len(b),int(b.y.sum()),int(b[p.FEATURES].notna().all(axis=1).sum()))==EXPECTED[o] and b.psu.nunique()==615 and b.stratum.nunique()==32,'Registered sample counts differ')
            with zipfile.ZipFile(args.archive) as z:raw=p.read(z,'PR',p.PR)
            frames,audit=reconstruct(raw,d);del raw
        audit.to_csv(args.out/'frame_reconciliation.csv',index=False)
        pd.DataFrame([r for o,f in frames.items() for r in subgroup_availability(o,f)]).to_csv(args.out/'response_availability_groups.csv',index=False)
        if not args.smoke:
            # Require exact final report frame; do not fit using a silently changed denominator.
            require(audit.final_report_frame_match.all() and (audit.design_exclusions==0).all(),'Final report frame mismatch or invalid design exclusions; inspect audit')
            require(audit.measured_sample_alignment_pass.all() and (audit.measured_outside_frame==0).all() and (audit.frame_only_psu_n==0).all() and (audit.measured_only_psu_n==0).all() and audit.psu_single_stratum.all(),'Measured sample alignment or PSU frame mismatch; inspect audit')
            env['frame_match']=True
        if args.audit_only:
            (args.out/'environment.json').write_text(json.dumps(env,indent=2)+'\n')
            st=dict(analysis_type=LABEL,mode='audit_only',synthetic=False,final=True,complete=True,frame_match=True,failed_tasks=0,model_fits=0)
            (args.out/'status.json').write_text(json.dumps(st,indent=2)+'\n');print(json.dumps(st,indent=2));return 0
        if not args.smoke:
            for directory,expected_label,is_smoke in [(args.smoke_dir,'synthetic_smoke_missingness_nonresponse_v6_5',True),(args.audit_dir,LABEL,False)]:
                st=json.loads((directory/'status.json').read_text());e=json.loads((directory/'environment.json').read_text())
                require(st.get('complete') is True and st.get('synthetic') is is_smoke and st.get('analysis_type')==expected_label and st.get('failed_tasks')==0,'Required local smoke/audit did not pass')
                for key in ['python','platform','versions','registered_pipeline_sha256','runner_sha256']:require(e[key]==env[key],'Required smoke/audit differs in environment or runner')
                if is_smoke:
                    require(st.get('local_gate_pass') is True and st.get('models')==list(p.GRID) and st.get('actual_rows',{}).get('performance')==40 and st.get('passed_checks',{}).get('smoke_original_prediction_checks')==8,'All-model smoke gate incomplete')
                else:
                    require(st.get('mode')=='audit_only' and st.get('frame_match') is True and e.get('archive_sha256')==env['archive_sha256'] and e.get('amendment_sha256')==env['amendment_sha256'],'Audit frame or provenance mismatch')
                env['smoke_reference' if is_smoke else 'audit_reference']={name:sha(directory/name) for name in ['status.json','environment.json']}
            ref=reference(args,env)
        (args.out/'environment.json').write_text(json.dumps(env,indent=2)+'\n')
        return run(args,d,frames,ref,env)
    except Exception as exc:
        # Message is used internally, not exported with potential raw rows/paths.
        (args.out/'environment.json').write_text(json.dumps(env,indent=2)+'\n')
        st=dict(analysis_type=env['analysis_type'],synthetic=args.smoke,final=True,complete=False,failed_tasks=1,error_type=type(exc).__name__,stage='preflight_or_run')
        (args.out/'status.json').write_text(json.dumps(st,indent=2)+'\n')
        print('Preflight/run stopped:',type(exc).__name__,flush=True)
        if isinstance(exc,RuntimeError):print(str(exc),flush=True)
        return 1
if __name__=='__main__':raise SystemExit(main())
