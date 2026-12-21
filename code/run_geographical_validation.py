"""V6.6 Ghana-only post-registration geographical sensitivity. Aggregate outputs only."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[key]='1'
import argparse, hashlib, json, platform, sys, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import scipy, sklearn, xgboost
from sklearn.metrics import roc_auc_score
import paper01_pipeline as p

ROOT=Path(__file__).resolve().parents[1]
PIPE='6ef897553523e9f873374ffd2080a951d554d598ddd12143823ec27a14800be8'
ARCHIVE='815579675318237e4aa68642ab0e5d44958d1be01dbd34f904922734f7eb1998'
ARCHIVED_METRICS='fcb986f9f3aec158eddff1a59de33d51a27f19815e33a5f0ddff13f34025b200'
LABEL='post_registration_supplementary_geographical_linux_v6_6'
SMOKE='synthetic_smoke_geographical_v6_6'
PINS={'numpy':'2.3.5','pandas':'2.2.3','scipy':'1.17.0','scikit-learn':'1.8.0','xgboost':'3.1.3'}
REF_HASHES={
 'status.json':'d8e99b80fab553fdb27486645ba9d92adb41ff0aba13f316c7c958dcd0062358',
 'environment.json':'de1e1130b6a50f756b98eccd97394bee69ce846e8e2af51945a394568a04832e',
 'performance.csv':'ab5805616481db129a41200d6c116c16b16ed715034c47691c67c1ec4f8304e7',
 'fold_log.csv':'12d396de6814f77c45dffdc333c50ae14e2265bf7e7c1552ed21a86b56202566',
 'baseline_checks.csv':'ac2bc80f49b33b41c1aeeed820e93cb38ef5aa53574b857b2910701f7a2292c6',
 'sample_audit.csv':'04e859654317470f5762d30b8b69372517d6d87ee21fe1919cff9688ab881327'}
EXPECTED={'anaemia':(4395,2367,3868),'stunting':(4422,860,3893)}
TOL=1e-7
METRICS=('auroc','brier','calibration_intercept','calibration_slope')
SCHEMES=('psu_original','psu_no_region','loro_no_region')
ARMS=('U','W')
def require(ok,msg):
    if not ok: raise RuntimeError(msg)
def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def versions():return {'numpy':np.__version__,'pandas':pd.__version__,'scipy':scipy.__version__,'scikit-learn':sklearn.__version__,'xgboost':xgboost.__version__}
def good(x):return bool(np.isfinite(x) and abs(x)<TOL)
def one(df,**fields):
    for key,value in fields.items():df=df[df[key]==value]
    require(len(df)==1,'Reference key missing or duplicated')
    return df.iloc[0]
def write_json(path,obj):
    temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n');temp.replace(path)
def write_csv(path,df):
    temp=path.with_suffix(path.suffix+'.tmp');df.to_csv(temp,index=False);temp.replace(path)

def synthetic():
    # Region is group-level, not independently assigned to individuals.
    d=p.synthetic()['synthetic'].copy()
    d['region']=d.stratum.astype(float)+1
    return {'synthetic':d}
def preflight(d,k,nregions):
    require(d.index.equals(pd.RangeIndex(len(d))),'Unexpected sample index')
    require(d.region.notna().all() and set(d.region)==set(range(1,nregions+1)),'Unexpected region coverage')
    require(d.w.gt(0).all() and np.isfinite(d.w).all() and set(d.y)=={0,1},'Invalid design or outcome')
    require(d.groupby('psu').region.nunique().max()==1 and d.groupby('psu').stratum.nunique().max()==1,'PSU crosses region or stratum')
    require(d.groupby('stratum').region.nunique().max()==1,'Stratum crosses region')
    regions=sorted(int(x) for x in d.region.unique())
    psu=p.splits(d,k,'cluster',42)
    loro=[(np.flatnonzero(d.region.to_numpy()!=r),np.flatnonzero(d.region.to_numpy()==r)) for r in regions]
    plans={};records=[]
    for scheme,outer in [('psu',psu),('loro',loro)]:
        coverage=np.zeros(len(d),int);plan=[]
        for j,(tr,te) in enumerate(outer):
            train=d.iloc[tr].reset_index(drop=True);test=d.iloc[te]
            require(len(test)>0 and train.y.nunique()==2,'Outer training/test infeasible')
            psu_overlap=len(set(train.psu)&set(test.psu))
            region_overlap=len(set(train.region)&set(test.region))
            require(psu_overlap==0 and (scheme!='loro' or (region_overlap==0 and test.region.nunique()==1 and train.region.nunique()==nregions-1)),'Geographical or PSU leakage')
            inner=p.splits(train,k,'cluster',43+j);cnt=np.zeros(len(train),int)
            for a,b in inner:
                require(not set(train.iloc[a].psu)&set(train.iloc[b].psu),'Inner PSU leakage')
                cnt[b]+=1
            require((cnt==1).all(),'Inner coverage')
            coverage[te]+=1
            # Counts of records and PSUs by holdout are not exported here.
            heldout=regions[j] if scheme=='loro' else None
            plan.append((tr,te,inner,heldout,psu_overlap,region_overlap))
            records.append(dict(validation=scheme,fold=j,heldout_region=heldout,outer_psu_overlap=psu_overlap,outer_region_overlap=region_overlap,inner_coverage_ok=True))
        require((coverage==1).all(),'Outer coverage')
        plans[scheme]=plan
    return plans,records

def region_safe(d):
    # Suppress the entire regional breakdown if any cell fails. Do not export
    # a suppressed region's counts, metric, or reason. Pooled outputs unaffected.
    return all(len(g)>=10 and g.psu.nunique()>=3 and all(len(g[g.y==val])>=10 and g[g.y==val].psu.nunique()>=3 for val in [0,1])
               for _,g in d.groupby('region'))
def regional_audit(d,safe):
    rows=[]
    for r,g in d.groupby('region',sort=True):
        z=dict(region=int(r),suppressed=not safe)
        if safe:z.update(n=len(g),cases=int(g.y.sum()),noncases=int((1-g.y).sum()),psus=g.psu.nunique(),strata=g.stratum.nunique(),weighted_prevalence_pct=100*np.average(g.y,weights=g.w),kish_n=float(g.w.sum()**2/np.dot(g.w,g.w)))
        rows.append(z)
    return rows

def hide_region(d):
    # Use the original fitter unchanged. All-missing region is necessarily
    # excluded by the registered training-only feature screen in every fit.
    x=d.copy();x['region']=np.nan
    require(x.region.isna().all(),'Region exclusion failed')
    return x

def fit_fold(train,test,inner,name,weighted,j,smoke,log,key):
    candidates=[]
    for ix,par in enumerate(p.GRID[name][:1] if smoke else p.GRID[name]):
        try:
            ip=np.full(len(train),np.nan);cover=np.zeros(len(train),int)
            for a,b in inner:
                require(not set(train.iloc[a].psu)&set(train.iloc[b].psu),'Inner overlap')
                ip[b]=p.fit_predict(train.iloc[a],train.iloc[b],name,par,42+j,weighted,True)
                cover[b]+=1
            require((cover==1).all() and np.isfinite(ip).all(),'Inner coverage or prediction failure')
            candidates.append((p.brier(train.y.to_numpy(),ip,train.w.to_numpy()),ix,par,ip))
        except Exception as exc:log.append(dict(**key,fold=j,candidate=ix,status='inner_failed',error_type=type(exc).__name__))
    for score,ix,par,ip in sorted(candidates,key=lambda t:(t[0],t[1])):
        try:
            pp=p.fit_predict(train,test,name,par,42+j,weighted,True)
            # Preserve original feasibility rule. No threshold metrics reported.
            p.threshold(train.y,ip,train.w)
            require(np.isfinite(pp).all() and ((pp>=0)&(pp<=1)).all(),'Invalid predictions')
            return pp,score,ix
        except Exception as exc:log.append(dict(**key,fold=j,candidate=ix,status='refit_failed',error_type=type(exc).__name__))
    raise RuntimeError('All candidates failed for fold')

def fit_scheme(d,plan,scheme,model,arm,smoke,log,outcome,progress=True):
    work=d if scheme=='psu_original' else hide_region(d)
    pred=np.full(len(d),np.nan);cover=np.zeros(len(d),int)
    key=dict(outcome=outcome,model=model,scheme=scheme,arm=arm)
    for j,(tr,te,inner,heldout,po,ro) in enumerate(plan):
        train=work.iloc[tr].reset_index(drop=True);test=work.iloc[te]
        if scheme!='psu_original':require(train.region.isna().all() and test.region.isna().all(),'Region exposed to fitter')
        pp,score,ix=fit_fold(train,test,inner,model,arm=='W',j,smoke,log,key)
        pred[te]=pp;cover[te]+=1
        log.append(dict(**key,fold=j,heldout_region=heldout,candidate=ix,status='selected',inner_brier=float(score),outer_psu_overlap=po,outer_region_overlap=ro,inner_coverage_ok=True,region_excluded=scheme!='psu_original'))
        if progress:print(outcome,model,scheme,arm,'fold',j+1,'/',len(plan),'complete',flush=True)
    require((cover==1).all() and np.isfinite(pred).all(),'Outer coverage')
    return pred

def within_region_auc(d,prob):
    # AUC conditional on comparing a positive/negative pair from the same
    # region. Weight regional AUCs by weighted positive × negative pair mass.
    num=den=0.
    for _,g in d.groupby('region',sort=True):
        y=g.y.to_numpy();w=g.w.to_numpy();mass=np.dot(w,y)*np.dot(w,1-y)
        if mass>0:
            num+=mass*roc_auc_score(y,prob[g.index.to_numpy()],sample_weight=w);den+=mass
    return float(num/den) if den>0 else np.nan
def arm_metrics(d,prob):
    v=p.metrics(d.y,prob,prob>=.5,d.w)
    require(all(np.isfinite(v[k]) for k in ('auroc','brier','calibration_intercept')),'Invalid pooled metric')
    return {**{k:float(v[k]) for k in METRICS},'calibration_slope_defined':bool(np.isfinite(v['calibration_slope'])),'within_region_auroc':within_region_auc(d,prob)}
def regional_performance(d,prob,safe):
    rows=[]
    for r,g in d.groupby('region',sort=True):
        z=dict(region=int(r),suppressed=not safe)
        if safe:
            pr=prob[g.index.to_numpy()]
            z.update(brier=float(p.brier(g.y,pr,g.w)),auroc=float(roc_auc_score(g.y,pr,sample_weight=g.w)))
        rows.append(z)
    return rows

def coefficients():
    cons={'training_'+s:{(s,'W'):1,(s,'U'):-1} for s in SCHEMES}
    for a in ARMS:
        cons['region_removal_psu_'+a]={('psu_no_region',a):1,('psu_original',a):-1}
        cons['geography_'+a]={('loro_no_region',a):1,('psu_no_region',a):-1}
    cons['geography_training_interaction']={('loro_no_region','W'):1,('loro_no_region','U'):-1,('psu_no_region','W'):-1,('psu_no_region','U'):1}
    return cons

def intervals(d,probs,point,nboot):
    cons=coefficients();keys=list(probs);y=d.y.to_numpy();w=d.w.to_numpy()
    rng=np.random.default_rng(4242)
    result={(c,m):[] for c in cons for m in ['brier','auroc']}
    for _ in range(nboot):
        ww=w*p.replicate_weights(d,rng)
        if min(np.dot(ww,y),np.dot(ww,1-y))<=0:continue
        scores={a:{'brier':p.brier(y,probs[a],ww),'auroc':roc_auc_score(y,probs[a],sample_weight=ww)} for a in keys}
        for (c,m),x in result.items():x.append(sum(coef*scores[a][m] for a,coef in cons[c].items()))
    require(all(len(x)==nboot for x in result.values()),'Incomplete conditional resampling')
    return [dict(contrast=c,metric=m,delta=float(sum(coef*point[a][m] for a,coef in cons[c].items())),lower=float(np.quantile(x,.025)),upper=float(np.quantile(x,.975)),successful_replicates=len(x),interval_type='conditional_fixed_predictions_pointwise') for (c,m),x in result.items()]

def prior_reference(args,env):
    path=args.sensitivity_dir
    for name,expected in REF_HASHES.items():require(sha(path/name)==expected,'V6.5 reference hash mismatch: '+name)
    st=json.loads((path/'status.json').read_text());old=json.loads((path/'environment.json').read_text())
    require(st.get('analysis_type')=='post_registration_supplementary_missingness_nonresponse_linux_v6_5' and st.get('complete') is True and st.get('synthetic') is False and st.get('local_gate_pass') is True and st.get('failed_tasks')==0,'V6.5 reference did not pass')
    for key in ['python','platform','versions','registered_pipeline_sha256','archive_sha256']:require(old[key]==env[key],'V6.5 environment mismatch: '+key)
    require(sha(ROOT/'evidence'/'registered_primary_performance.csv')==ARCHIVED_METRICS,'Original archived metric file hash mismatch')
    env['sensitivity_reference_sha256']=dict(REF_HASHES);env['registered_reference_sha256']=ARCHIVED_METRICS
    return (pd.read_csv(path/'performance.csv'),pd.read_csv(path/'fold_log.csv'),pd.read_csv(path/'baseline_checks.csv'),pd.read_csv(path/'sample_audit.csv'))

def ref_gate(o,model,arm,vals,log,ref,archived,tables):
    prev=one(ref[0],outcome=o,model=model,variant='base',arm=arm,evaluation='design')
    conf='E6' if arm=='U' else 'E8'
    a=one(archived,outcome=o,model=model,variant='primary',seed=42,configuration=conf)
    require(int(prev.n)==int(a.n)==int(vals['n']),'Reference sample count differs')
    ok=True
    for m in METRICS:
        diff=vals[m]-float(prev[m]);passed=good(diff);ok &= passed
        tables['v65_metric_checks'].append(dict(outcome=o,model=model,arm=arm,metric=m,v65=float(prev[m]),v66=vals[m],difference=diff,passed=passed))
        old=one(ref[2],outcome=o,model=model,arm=arm,metric=m)
        delta=vals[m]-float(a[m]);archpass=good(delta)
        require(good(float(old.registered)-float(a[m])),'Archived reference numeric mismatch')
        tables['baseline_checks'].append(dict(outcome=o,model=model,arm=arm,metric=m,registered=float(a[m]),v66=vals[m],difference=delta,passed=archpass,v65_archival_pass=bool(old.passed)))
    selected=[r for r in log if r['outcome']==o and r['model']==model and r['scheme']=='psu_original' and r['arm']==arm and r.get('status')=='selected']
    require(len(selected)==5,'Original baseline fold count')
    for r in selected:
        q=one(ref[1],outcome=o,model=model,variant='base',arm=arm,fold=r['fold'],status='selected')
        diff=r['inner_brier']-float(q.inner_brier);passed=bool(r['candidate']==int(q.candidate) and good(diff) and q.outer_psu_overlap==0 and bool(q.inner_coverage_ok));ok &= passed
        tables['v65_candidate_checks'].append(dict(outcome=o,model=model,arm=arm,fold=r['fold'],v65_candidate=int(q.candidate),v66_candidate=r['candidate'],inner_brier_difference=diff,passed=passed))
    require(ok,'V6.5 original baseline metric or candidate check failed')

def run(args,datasets,plans,env,ref):
    k,nreg,nboot=(3,4,30) if args.smoke else (5,16,2000)
    out=args.out
    tables={name:[] for name in ['performance','regional_performance','paired_conditional_intervals','fold_log','baseline_checks','v65_metric_checks','v65_candidate_checks','smoke_original_prediction_checks','failures']}
    heads={'performance':['outcome','model','scheme','arm','n',*METRICS,'within_region_auroc'],
           'regional_performance':['outcome','model','scheme','arm','region','suppressed','brier','auroc'],
           'paired_conditional_intervals':['outcome','model','contrast','metric','delta','lower','upper','successful_replicates'],
           'fold_log':['outcome','model','scheme','arm','fold','candidate','status'],
           'baseline_checks':['outcome','model','arm','metric','registered','v66','difference','passed'],
           'v65_metric_checks':['outcome','model','arm','metric','v65','v66','difference','passed'],
           'v65_candidate_checks':['outcome','model','arm','fold','v65_candidate','v66_candidate','inner_brier_difference','passed'],
           'smoke_original_prediction_checks':['outcome','model','arm','max_abs_difference','passed'],
           'failures':['outcome','model','stage','error_type']}
    n=len(datasets)*len(p.GRID)
    expected={'performance':6*n,'regional_performance':4*n*nreg,'paired_conditional_intervals':16*n,'selected_fold_rows':n*(4*k+2*nreg),
              'baseline_checks':0 if args.smoke else 8*n,'v65_metric_checks':0 if args.smoke else 8*n,'v65_candidate_checks':0 if args.smoke else 2*k*n,'smoke_original_prediction_checks':2*n if args.smoke else 0}
    def save(final=False):
        for name,rows in tables.items():
            write_csv(out/(name+'.csv'),pd.DataFrame(rows,columns=None if rows else heads[name]).assign(analysis_type=env['analysis_type']))
        actual={name:sum(r.get('status')=='selected' for r in tables['fold_log']) if name=='selected_fold_rows' else len(tables[name]) for name in expected}
        passed={name:sum(r.get('passed') is True for r in tables[name]) for name in ['baseline_checks','v65_metric_checks','v65_candidate_checks','smoke_original_prediction_checks']}
        gate=all(passed[name]==expected[name] for name in ['v65_metric_checks','v65_candidate_checks','smoke_original_prediction_checks'])
        status=dict(analysis_type=env['analysis_type'],synthetic=args.smoke,final=final,complete=bool(final and actual==expected and gate and not tables['failures']),models=list(p.GRID),
            expected_rows=expected,actual_rows=actual,failed_tasks=len(tables['failures']),passed_checks=passed,local_gate_pass=gate,
            registered_all_pass=None if args.smoke else passed['baseline_checks']==expected['baseline_checks'],registered_gate='not_applicable_smoke' if args.smoke else 'archival_diagnostic_only; strict runner unchanged',
            candidate_failure_records=sum(r.get('status')!='selected' for r in tables['fold_log']),undefined_calibration_slopes=sum(not r['calibration_slope_defined'] for r in tables['performance']),
            suppressed_regional_rows=sum(bool(r['suppressed']) for r in tables['regional_performance']),conditional_intervals=True,pipeline_sha256=PIPE)
        write_json(out/'status.json',status);return status
    save()
    archive=None if args.smoke else pd.read_csv(ROOT/'evidence'/'registered_primary_performance.csv')
    for o,d in datasets.items():
        safe=region_safe(d)
        for model in p.GRID:
            print(o,model,'starting geographical comparison',flush=True);start=time.monotonic();stage='fit';probs={};point={};rows=[];regionrows=[]
            try:
                for s in SCHEMES:
                    for arm in ARMS:
                        stage='fit';pred=fit_scheme(d,plans[o]['loro' if s=='loro_no_region' else 'psu'],s,model,arm,args.smoke,tables['fold_log'],o)
                        probs[s,arm]=pred;vals=arm_metrics(d,pred);point[s,arm]=vals
                        rows.append(dict(outcome=o,model=model,scheme=s,arm=arm,n=len(d),**vals))
                        if s=='psu_original':
                            stage='baseline_gate'
                            if args.smoke:
                                independent,_,_,_=p.nested(d,k,'cluster','cluster',model,arm=='W',42,True,True)
                                diff=float(np.max(np.abs(independent-pred)));ok=good(diff)
                                tables['smoke_original_prediction_checks'].append(dict(outcome=o,model=model,arm=arm,max_abs_difference=diff,passed=ok));require(ok,'Independent original smoke prediction check failed')
                            else:ref_gate(o,model,arm,dict(n=len(d),**vals),tables['fold_log'],ref,archive,tables)
                        else:regionrows.extend(dict(outcome=o,model=model,scheme=s,arm=arm,**r) for r in regional_performance(d,pred,safe))
                stage='conditional_bootstrap';iv=intervals(d,probs,point,nboot)
                require(len(iv)==16 and len(regionrows)==4*nreg,'Contrast or regional row count')
                tables['performance'].extend(rows);tables['regional_performance'].extend(regionrows);tables['paired_conditional_intervals'].extend(dict(outcome=o,model=model,**r) for r in iv)
                print(o,model,'complete',round(time.monotonic()-start,1),'s',flush=True)
            except Exception as exc:
                tables['failures'].append(dict(outcome=o,model=model,stage=stage,error_type=type(exc).__name__))
                print(o,model,'FAILED',stage,type(exc).__name__,flush=True)
            save()
    status=save(True);print(json.dumps(status,indent=2),flush=True);return 0 if status['complete'] else 1

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--archive',type=Path);a.add_argument('--out',type=Path,required=True);a.add_argument('--sensitivity-dir',type=Path,default=ROOT/'Ghana_Missingness_Nonresponse_Linux_V65')
    mode=a.add_mutually_exclusive_group();mode.add_argument('--smoke',action='store_true');mode.add_argument('--audit-only',action='store_true')
    a.add_argument('--smoke-dir',type=Path,default=ROOT/'smoke_v66_geographical');a.add_argument('--audit-dir',type=Path,default=ROOT/'Ghana_Geographical_Audit_V66')
    for flag in ['amendment-recorded','ethics-confirmed','dhs-environment-confirmed']:a.add_argument('--'+flag,action='store_true')
    args=a.parse_args()
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):a.error('Choose a fresh output directory')
    if args.smoke and args.archive:a.error('Smoke cannot accept a real archive')
    if not args.smoke:
        if not(args.archive and args.amendment_recorded and args.ethics_confirmed and args.dhs_environment_confirmed):a.error('Empirical access requires actual confirmed governance conditions and archive')
        if sys.platform!='linux' or sys.version_info[:3]!=(3,13,5) or versions()!=PINS:a.error('Actual data require the existing pinned Linux environment')
    require(sha(p.__file__)==PIPE,'Registered pipeline hash mismatch')
    env=dict(analysis_type=SMOKE if args.smoke else LABEL,python=sys.version,platform=platform.platform(),versions=versions(),registered_pipeline_sha256=PIPE,runner_sha256=sha(__file__),tolerance=TOL,
             amendment_recorded=args.amendment_recorded,ethics_confirmed=args.ethics_confirmed,dhs_environment_confirmed=args.dhs_environment_confirmed)
    args.out.mkdir(parents=True,exist_ok=True)
    # Encoder warnings contain no useful new information in this design. Never
    # suppress fit warnings that the registered fitter treats as failures.
    warnings.filterwarnings('ignore',message='Found unknown categories in columns.*',category=UserWarning)
    try:
        ref=None;k,nreg=(3,4) if args.smoke else (5,16)
        if args.smoke:
            datasets=synthetic();sample=pd.DataFrame([dict(outcome=o,n=len(d),cases=int(d.y.sum()),clusters=d.psu.nunique(),strata=d.stratum.nunique()) for o,d in datasets.items()])
        else:
            env['archive_sha256']=sha(args.archive);require(env['archive_sha256']==ARCHIVE,'Original DHS archive hash mismatch')
            env['amendment_sha256']=sha(ROOT/'GEOGRAPHICAL_V6_6_AMENDMENT.md')
            ref=prior_reference(args,env)
            # Reusing exact archive/pipeline and the accepted V6.5 sample audit.
            datasets,sample,_,_=p.prepare(args.archive)
            require(set(datasets)==set(EXPECTED),'Unexpected outcomes')
            for o,d in datasets.items():
                require((len(d),int(d.y.sum()),int(d[p.FEATURES].notna().all(axis=1).sum()))==EXPECTED[o] and d.psu.nunique()==615 and d.stratum.nunique()==32,'Registered sample counts differ')
                x=one(sample,outcome=o);y=one(ref[3],outcome=o)
                require(all(good(float(x[c])-float(y[c])) for c in sample if c!='outcome'),'V6.5 sample audit differs')
        plans={};preflight_rows=[];region_rows=[]
        for o,d in datasets.items():
            plans[o],rows=preflight(d,k,nreg);preflight_rows.extend(dict(outcome=o,**r) for r in rows)
            region_rows.extend(dict(outcome=o,**r) for r in regional_audit(d,region_safe(d)))
        write_csv(args.out/'sample_audit.csv',sample)
        write_csv(args.out/'fold_preflight.csv',pd.DataFrame(preflight_rows))
        write_csv(args.out/'region_audit.csv',pd.DataFrame(region_rows))
        env['sample_and_fold_preflight_pass']=True
        if args.audit_only:
            write_json(args.out/'environment.json',env)
            status=dict(analysis_type=LABEL,mode='audit_only',synthetic=False,complete=True,final=True,failed_tasks=0,model_fits=0,preflight_pass=True,fold_preflight_rows=len(preflight_rows),region_audit_rows=len(region_rows))
            write_json(args.out/'status.json',status);print(json.dumps(status,indent=2));return 0
        if not args.smoke:
            for directory,typ in [(args.smoke_dir,'smoke'),(args.audit_dir,'audit')]:
                st=json.loads((directory/'status.json').read_text());old=json.loads((directory/'environment.json').read_text())
                require(st.get('complete') is True and st.get('failed_tasks')==0,'Required local '+typ+' incomplete')
                for key in ['python','platform','versions','registered_pipeline_sha256','runner_sha256']:require(old[key]==env[key],'Local '+typ+' environment or runner mismatch')
                if typ=='smoke':
                    require(st.get('analysis_type')==SMOKE and st.get('synthetic') is True and st.get('local_gate_pass') is True and st.get('models')==list(p.GRID) and st.get('actual_rows')=={'performance':24,'regional_performance':64,'paired_conditional_intervals':64,'selected_fold_rows':80,'baseline_checks':0,'v65_metric_checks':0,'v65_candidate_checks':0,'smoke_original_prediction_checks':8},'Incomplete four-model smoke gate')
                else:
                    require(st.get('mode')=='audit_only' and st.get('synthetic') is False and st.get('preflight_pass') is True and st.get('fold_preflight_rows')==42 and st.get('region_audit_rows')==32,'Audit fold and sample gate failed')
                    for key in ['archive_sha256','amendment_sha256','sensitivity_reference_sha256','registered_reference_sha256']:require(old[key]==env[key],'Audit provenance mismatch')
                    for name in ['sample_audit.csv','fold_preflight.csv','region_audit.csv']:require(sha(directory/name)==sha(args.out/name),'Audit table mismatch')
                env[typ+'_reference']={name:sha(directory/name) for name in ['status.json','environment.json']}
        write_json(args.out/'environment.json',env)
        return run(args,datasets,plans,env,ref)
    except Exception as exc:
        write_json(args.out/'environment.json',env);write_json(args.out/'status.json',dict(analysis_type=env['analysis_type'],synthetic=args.smoke,complete=False,final=True,failed_tasks=1,stage='preflight_or_run',error_type=type(exc).__name__))
        print('Stopped:',type(exc).__name__,flush=True)
        if isinstance(exc,RuntimeError):print(str(exc),flush=True)
        return 1
if __name__=='__main__':raise SystemExit(main())
