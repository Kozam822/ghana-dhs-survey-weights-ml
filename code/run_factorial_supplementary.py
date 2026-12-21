"""V6.4 supplementary training-weight × tuning-weight factorial, Ghana only.
Uses unchanged V6.2 fit and intervals. All archival mismatches remain failures of
archival reproduction, not failures of the new local-only supplementary gate.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import argparse, hashlib, json, platform, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import scipy, sklearn, xgboost
from threadpoolctl import threadpool_info
import paper01_pipeline as p
import run_phase1_5 as original

ROOT=Path(__file__).resolve().parents[1]
LABEL='post_registration_supplementary_factorial_linux_v6_4'
TOL=1e-7
PIPE='6ef897553523e9f873374ffd2080a951d554d598ddd12143823ec27a14800be8'
STRICT='4bb617bcad2be8cee653ea058c3b6036d5183cd6ecb95979eb35f5148a32404a'
ARCHIVE='815579675318237e4aa68642ab0e5d44958d1be01dbd34f904922734f7eb1998'
PINS={'numpy':'2.3.5','pandas':'2.2.3','scipy':'1.17.0','scikit-learn':'1.8.0','xgboost':'3.1.3'}
ARMS=('UU','UW','WU','WW'); MODELS=tuple(p.GRID); METRICS=tuple(original.METRICS)
BASE=(('UW','E6','A',False),('WW','E8','B',True))
SAMPLES={'anaemia':(4395,2367),'stunting':(4422,860)}
EXPECTED_CONTRASTS={'training_at_weighted_tuning':{'WW':1,'UW':-1},'training_at_unweighted_tuning':{'WU':1,'UU':-1},'tuning_at_unweighted_training':{'UW':1,'UU':-1},'tuning_at_weighted_training':{'WW':1,'WU':-1},'interaction':{'WW':1,'WU':-1,'UW':-1,'UU':1}}

def require(ok,msg):
    if not ok: raise RuntimeError(msg)
def sha(path):
    with Path(path).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def versions(): return {'numpy':np.__version__,'pandas':pd.__version__,'scipy':scipy.__version__,'scikit-learn':sklearn.__version__,'xgboost':xgboost.__version__}
def good(x): return bool(np.isfinite(x) and abs(x)<TOL)
def read_one(tab, **filters):
    q=tab
    for k,v in filters.items():q=q[q[k]==v]
    require(len(q)==1,'Missing or duplicate reference row')
    return q.iloc[0]

def reference_tables(basefile, prior):
    """Use only aggregate accepted V6.3 metrics/candidates, not predictions."""
    status=json.loads((prior/'status.json').read_text()); env=json.loads((prior/'environment.json').read_text())
    require(status.get('analysis_type')=='post_registration_supplementary_linux_v6_3' and status.get('synthetic') is False and status.get('complete') is True and status.get('local_gate_pass') is True and status.get('failed_tasks')==0,'Phase 8 reference not accepted')
    require(status.get('actual_rows',{}).get('performance')==32 and status.get('actual_rows',{}).get('selected_fold_rows')==160,'Incomplete Phase 8 reference')
    require(env.get('registered_pipeline_sha256')==PIPE and env.get('archive_sha256')==ARCHIVE and env.get('registered_reference_sha256')==sha(basefile),'Phase 8 reference hashes differ')
    require(env.get('versions')==versions() and env.get('python')==sys.version and env.get('platform')==platform.platform(),'Phase 8 environment differs; investigate before fitting')
    base=pd.read_csv(basefile); priorperf=pd.read_csv(prior/'performance.csv'); priorfold=pd.read_csv(prior/'fold_log.csv')
    require(len(priorperf)==32 and len(priorfold[priorfold.status=='selected'])==160,'Phase 8 reference rows missing')
    refs={}; phase8={}; choices={}
    for o,(n,_) in SAMPLES.items():
        for m in MODELS:
            for arm,conf,a,_ in BASE:
                r=read_one(base,outcome=o,model=m,configuration=conf,variant='primary',seed=42)
                q=read_one(priorperf,outcome=o,model=m,arm=a)
                require(int(r['n'])==n and int(q['n'])==n,'Reference sample size mismatch')
                refs[o,m,arm]={k:float(r[k]) for k in METRICS};phase8[o,m,arm]={k:float(q[k]) for k in METRICS}
                require(all(np.isfinite(list(refs[o,m,arm].values()))) and all(np.isfinite(list(phase8[o,m,arm].values()))),'Nonfinite reference metrics')
                for j in range(5):
                    v=read_one(priorfold,outcome=o,model=m,arm=a,fold=j,status='selected')
                    require(v.outer_psu_overlap==0 and bool(v.inner_coverage_ok),'Prior validation audit failed')
                    choices[o,m,arm,j]=(int(v.candidate),float(v.inner_brier))
    return refs,phase8,choices

def independent(d,model,k,weighted,smoke):
    # V6.2 factorial smoke uses up to TWO grid candidates, unlike p.nested's
    # one-candidate smoke. Narrow the in-memory grid ONLY on synthetic data,
    # then use the unmodified original nested fitter on that same grid.
    if smoke:
        full=p.GRID[model]
        try:
            p.GRID[model]=full[:2]
            return p.nested(d,k,'cluster','cluster',model,weighted,42,True,False)
        finally: p.GRID[model]=full
    return p.nested(d,k,'cluster','cluster',model,weighted,42,True,False)

def evaluate(args,datasets,refs,phase8,choices,prov):
    k,nboot=(3,30) if args.smoke else (5,2000)
    label='synthetic_smoke_factorial_v6_4' if args.smoke else LABEL
    names=['performance','paired_conditional_intervals','fold_log','baseline_checks','local_baseline_checks','local_prediction_checks','local_candidate_checks','phase8_metric_checks','phase8_candidate_checks','same_candidate_prediction_checks','failures']
    tab={name:[] for name in names}
    headers={
      'performance':['arm','n',*METRICS], 'paired_conditional_intervals':['contrast','metric','delta','lower','upper','successful_replicates','interval_type'],
      'fold_log':['fold','arm','candidate','status'], 'baseline_checks':['arm','metric','registered','supplementary','difference','passed'],
      'local_baseline_checks':['arm','metric','independent_local','supplementary','difference','passed'], 'local_prediction_checks':['arm','max_abs_difference','passed'],
      'local_candidate_checks':['arm','fold','independent_candidate','supplementary_candidate','inner_brier_difference','passed'],
      'phase8_metric_checks':['arm','metric','phase8','supplementary','difference','passed'], 'phase8_candidate_checks':['arm','fold','phase8_candidate','supplementary_candidate','inner_brier_difference','passed'],
      'same_candidate_prediction_checks':['fold','training_weight','candidate_unweighted_tuning','candidate_weighted_tuning','same_candidate','max_abs_difference','passed'],
      'failures':['stage','error_type']}
    n=len(datasets)*len(args.models)
    expected={'performance':4*n,'paired_conditional_intervals':10*n,'selected_fold_rows':4*k*n,'baseline_checks':0 if args.smoke else 8*n,'local_baseline_checks':8*n,'local_prediction_checks':2*n,'local_candidate_checks':2*k*n,'phase8_metric_checks':0 if args.smoke else 8*n,'phase8_candidate_checks':0 if args.smoke else 2*k*n,'same_candidate_prediction_checks':2*k*n}
    gate_names=['local_baseline_checks','local_prediction_checks','local_candidate_checks','same_candidate_prediction_checks']+([] if args.smoke else ['phase8_metric_checks','phase8_candidate_checks'])
    def save(final=False):
        for name,rr in tab.items():pd.DataFrame(rr,columns=None if rr else ['analysis_type','outcome','model',*headers[name]]).to_csv(args.out/(name+'.csv'),index=False)
        actual={name:len(tab[name]) for name in expected if name!='selected_fold_rows'}
        actual['selected_fold_rows']=sum(q.get('status')=='selected' for q in tab['fold_log'])
        counts={name:sum(q['passed'] is True for q in tab[name]) for name in ['baseline_checks','local_baseline_checks','local_prediction_checks','local_candidate_checks','phase8_metric_checks','phase8_candidate_checks']}
        # A differing candidate is not an error. Require equal probabilities only for shared candidates.
        shared=[q for q in tab['same_candidate_prediction_checks'] if q['same_candidate']]
        same_ok=all(q['passed'] is True for q in shared) and len(tab['same_candidate_prediction_checks'])==expected['same_candidate_prediction_checks']
        gates=all(counts[name]==expected[name] for name in gate_names if name!='same_candidate_prediction_checks') and same_ok
        status=dict(analysis_type=label,synthetic=args.smoke,final=final,complete=bool(final and actual==expected and gates and not tab['failures']),models=list(args.models),expected_rows=expected,actual_rows=actual,failed_tasks=len(tab['failures']),passed_checks=counts,shared_candidate_fold_comparisons=len(shared),shared_candidate_checks_passed=sum(q['passed'] is True for q in shared),registered_all_pass=None if args.smoke else counts['baseline_checks']==expected['baseline_checks'],registered_gate='not_applicable_smoke' if args.smoke else 'archival_diagnostic_only; strict runner unchanged',local_gate_pass=gates,conditional_intervals=True,candidate_failure_records=sum(q.get('status')!='selected' for q in tab['fold_log']),pipeline_sha256=prov['registered_pipeline_sha256'])
        (args.out/'status.json').write_text(json.dumps(status,indent=2)+'\n');return status
    save()
    for o,d in datasets.items():
        for m in args.models:
            key=dict(analysis_type=label,outcome=o,model=m);stage='factorial_fit';t=time.monotonic()
            try:
                print(o,m,'starting four-arm factorial',flush=True)
                pred,logs=original.fit(d,m,k,args.smoke); tab['fold_log'].extend(dict(**key,**q) for q in logs)
                require(set(pred)==set(ARMS),'Unexpected arm set')
                require(all(np.asarray(pr).shape==(len(d),) and np.isfinite(pr).all() and (pr>=0).all() and (pr<=1).all() for pr in pred.values()),'Invalid probability array')
                selected=[q for q in logs if q.get('status')=='selected']; look={(q['fold'],q['arm']):q for q in selected}
                require(len(selected)==4*k and set(look)=={(j,a) for j in range(k) for a in ARMS},'Missing or duplicate selected fold-arm records')
                require(all(q['outer_psu_overlap']==0 and tuple(original.ARMS[q['arm']])==(q['training_weight'],q['tuning_weight']) and np.isfinite(q['tuning_brier']) for q in selected),'Fold audit failed')
                point={a:{metric:v[metric] for metric in METRICS} for a,pr in pred.items() for v in [p.metrics(d.y,pr,pr>=.5,d.w)]}
                require(all(np.isfinite(list(v.values())).all() for v in point.values()),'Invalid arm metric')
                stage='shared_candidate_prediction_audit'; localok=True
                for j,(_,te) in enumerate(p.splits(d,k,'cluster',42)):
                    for aa,bb,fw in [('UU','UW',False),('WU','WW',True)]:
                        ca,cb=look[j,aa]['candidate'],look[j,bb]['candidate'];same=bool(ca==cb);diff=float(np.max(np.abs(pred[aa][te]-pred[bb][te])))
                        ok=good(diff) if same else None
                        if same:localok &= ok
                        tab['same_candidate_prediction_checks'].append(dict(**key,fold=j,training_weight=fw,candidate_unweighted_tuning=ca,candidate_weighted_tuning=cb,same_candidate=same,max_abs_difference=diff,passed=ok))
                stage='archival_and_phase8_checks';arch_n=0
                if not args.smoke:
                    for a,conf,_,_ in BASE:
                        for metric in METRICS:
                            actual=float(point[a][metric]);r=refs[o,m,a][metric];diff=actual-r;ok=good(diff);arch_n+=ok
                            tab['baseline_checks'].append(dict(**key,arm=a,configuration=conf,metric=metric,registered=r,supplementary=actual,difference=diff,passed=ok))
                            r=phase8[o,m,a][metric];diff=actual-r;ok=good(diff);localok &= ok
                            tab['phase8_metric_checks'].append(dict(**key,arm=a,metric=metric,phase8=r,supplementary=actual,difference=diff,passed=ok))
                        for j in range(k):
                            choice,loss=choices[o,m,a,j];q=look[j,a];diff=float(q['tuning_brier']-loss);ok=bool(q['candidate']==choice and good(diff));localok &= ok
                            tab['phase8_candidate_checks'].append(dict(**key,arm=a,fold=j,phase8_candidate=choice,supplementary_candidate=q['candidate'],inner_brier_difference=diff,passed=ok))
                stage='independent_local_checks'
                for a,conf,_,weighted in BASE:
                    print(o,m,a,'independent original-fitter check',flush=True)
                    pr,hard,ll,_=independent(d,m,k,weighted,args.smoke)
                    require(np.asarray(pr).shape==(len(d),) and np.isfinite(pr).all(),'Independent prediction invalid')
                    diff=float(np.max(np.abs(pr-pred[a])));ok=good(diff);localok &= ok
                    tab['local_prediction_checks'].append(dict(**key,arm=a,configuration=conf,max_abs_difference=diff,passed=ok))
                    vals=p.metrics(d.y,pr,hard,d.w)
                    for metric in METRICS:
                        actual=float(point[a][metric]);r=float(vals[metric]);diff=actual-r;ok=good(diff);localok &= ok
                        tab['local_baseline_checks'].append(dict(**key,arm=a,configuration=conf,metric=metric,independent_local=r,supplementary=actual,difference=diff,passed=ok))
                    sl=[q for q in ll if q.get('status')=='selected'];require(len(sl)==k and {q['fold'] for q in sl}==set(range(k)),'Independent selected folds invalid')
                    for q in sl:
                        v=look[q['fold'],a];diff=float(v['tuning_brier']-q['inner_brier']);ok=bool(v['candidate']==q['candidate'] and good(diff));localok &= ok
                        tab['local_candidate_checks'].append(dict(**key,arm=a,fold=q['fold'],independent_candidate=q['candidate'],supplementary_candidate=v['candidate'],inner_brier_difference=diff,passed=ok))
                require(localok,'Supplementary local/cross-phase agreement failed')
                stage='conditional_bootstrap';iv=original.intervals(d,pred,point,nboot)
                expect={(cc,metric) for cc in EXPECTED_CONTRASTS for metric in ('auroc','brier')}
                require(len(iv)==10 and {(q['contrast'],q['metric']) for q in iv}==expect,'Wrong factorial contrasts')
                require(all(np.isfinite([q['delta'],q['lower'],q['upper']]).all() and q['lower']<=q['upper'] and 0<q['successful_replicates']<=nboot for q in iv),'Invalid interval')
                require(len({q['successful_replicates'] for q in iv})==1,'Unequal conditional draw counts')
                for q in iv:
                    delta=sum(coef*point[a][q['metric']] for a,coef in EXPECTED_CONTRASTS[q['contrast']].items())
                    require(abs(delta-q['delta'])<1e-12,'Contrast direction or point estimate error')
                tab['performance'].extend(dict(**key,arm=a,n=len(d),**point[a]) for a in ARMS)
                tab['paired_conditional_intervals'].extend(dict(**key,**q) for q in iv)
                print(o,m,'complete',round(time.monotonic()-t,1),'s | archival checks:', 'n/a' if args.smoke else str(arch_n)+'/8',flush=True)
            except Exception as exc:
                tab['failures'].append(dict(**key,stage=stage,error_type=type(exc).__name__));print(o,m,'FAILED',stage,type(exc).__name__,flush=True)
            save()
    status=save(final=True);print(json.dumps(status,indent=2),flush=True);return 0 if status['complete'] else 1

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--out',type=Path,required=True);a.add_argument('--archive',type=Path);a.add_argument('--phase8-dir',type=Path,default=ROOT/'Ghana_Phase8_Supplementary_Linux_V63');a.add_argument('--smoke',action='store_true');a.add_argument('--models',nargs='+',choices=MODELS,default=list(MODELS));a.add_argument('--amendment-recorded',action='store_true');a.add_argument('--ethics-confirmed',action='store_true');a.add_argument('--dhs-environment-confirmed',action='store_true');args=a.parse_args()
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):a.error('Use a fresh output directory')
    if len(set(args.models))!=len(args.models):a.error('Duplicate model')
    if args.smoke and args.archive:a.error('Synthetic smoke cannot accept archive')
    if not args.smoke:
        if not(args.archive and args.amendment_recorded and args.ethics_confirmed and args.dhs_environment_confirmed):a.error('Actual data require all confirmed governance/amendment conditions and archive')
        if tuple(args.models)!=MODELS or sys.platform!='linux' or sys.version_info[:3]!=(3,13,5) or versions()!=PINS:a.error('Empirical run requires all four models, Linux and exact Python/package pins')
    if sha(p.__file__)!=PIPE or sha(original.__file__)!=STRICT:a.error('Original pipeline/factorial runner hash mismatch')
    if tuple(original.ARMS)!=ARMS or original.CONTRASTS!=EXPECTED_CONTRASTS or METRICS!=('auroc','brier','calibration_intercept','calibration_slope'):a.error('Original arm, contrast or metric specification mismatch')
    prov=dict(analysis_type='synthetic_smoke_factorial_v6_4' if args.smoke else LABEL,python=sys.version,platform=platform.platform(),versions=versions(),registered_pipeline_sha256=PIPE,strict_factorial_sha256=STRICT,supplementary_runner_sha256=sha(__file__),threadpools=[{k:v for k,v in q.items() if k!='filepath'} for q in threadpool_info()],tolerance=TOL,amendment_recorded=args.amendment_recorded,ethics_confirmed=args.ethics_confirmed,dhs_environment_confirmed=args.dhs_environment_confirmed)
    refs={};phase8={};choices={};summary=None
    if args.smoke: ds=p.synthetic()
    else:
        base=ROOT/'evidence'/'registered_primary_performance.csv'; amend=ROOT/'FACTORIAL_V6_4_AMENDMENT.md'
        if not base.is_file() or not amend.is_file():a.error('Archived baseline or dated amendment missing')
        if sha(args.archive)!=ARCHIVE:a.error('Archive hash mismatch')
        refs,phase8,choices=reference_tables(base,args.phase8_dir)
        prov.update(archive_sha256=ARCHIVE,registered_reference_sha256=sha(base),amendment_sha256=sha(amend),phase8_reference_sha256={f:sha(args.phase8_dir/f) for f in ['environment.json','status.json','performance.csv','fold_log.csv']})
        ds,summary,_,_=p.prepare(args.archive)
        require(set(ds)==set(SAMPLES),'Outcome mismatch')
        for o,d in ds.items():require((len(d),int(d.y.sum()))==SAMPLES[o] and d.psu.nunique()==615 and d.stratum.nunique()==32,'Registered sample/design mismatch')
    args.out.mkdir(parents=True,exist_ok=True);(args.out/'environment.json').write_text(json.dumps(prov,indent=2)+'\n')
    if summary is not None:summary.to_csv(args.out/'sample_audit.csv',index=False)
    return evaluate(args,ds,refs,phase8,choices,prov)
if __name__=='__main__':raise SystemExit(main())
