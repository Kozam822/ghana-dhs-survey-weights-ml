"""Post-registration supplementary experiments. Aggregate release only; private OOF cache must not be distributed."""
import os
for v in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS']: os.environ[v]='1'
import argparse,itertools,json,time,warnings,traceback
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.exceptions import ConvergenceWarning
from xgboost import XGBClassifier
import paper01_pipeline as P
from cached_fit import transform as cache_transform, predict as cache_predict
warnings.filterwarnings('ignore',category=FutureWarning)
MODELS=['LR','EN','RF','XGB']; OUTCOMES=['anaemia','stunting']
GRID={'EN':P.GRID['EN']+[dict(C=c,l1_ratio=r) for c,r in itertools.product([.01,.03,.3,3.],[.25,.75])]+[dict(C=c,l1_ratio=.5) for c in [.1,1,10]],'RF':P.GRID['RF']+[dict(n_estimators=n,max_depth=d,min_samples_leaf=m,max_features=f) for n,d,m,f in [(200,2,20,'sqrt'),(200,6,2,'sqrt'),(200,12,5,.5),(200,None,5,.5),(400,6,20,1.),(400,12,10,.5)]],'XGB':P.GRID['XGB']+[dict(n_estimators=n,max_depth=d,learning_rate=l,subsample=s,colsample_bytree=c,reg_lambda=r) for n,d,l,s,c,r in [(100,1,.05,1.,1.,1.),(300,1,.03,1.,1.,5.),(300,2,.05,.8,.8,10.),(100,3,.1,.8,.8,1.),(300,3,.03,1.,.8,1.),(150,5,.05,.8,.8,10.),(100,2,.1,1.,1.,5.),(300,4,.03,.7,.7,20.),(250,2,.03,1.,1.,20.),(150,3,.05,1.,1.,.1),(300,5,.03,.8,.8,5.),(250,3,.05,.7,.7,20.)]]}
FIXED={'LR':{},'EN':dict(C=.1,l1_ratio=.5),'RF':dict(n_estimators=200,max_depth=6,min_samples_leaf=10,max_features='sqrt'),'XGB':dict(n_estimators=150,max_depth=2,learning_rate=.05,subsample=1.,colsample_bytree=1.,reg_lambda=1.)}
D=None; CACHE=None; SIM_RETRIES=[]

def init(archive,cache):
 global D,CACHE
 CACHE=Path(cache); CACHE.mkdir(parents=True,exist_ok=True)
 D=P.prepare(archive)[0] if archive else None

def metric(y,p,w=None):
 return {'auroc':float(roc_auc_score(y,p,sample_weight=w)),'brier':float(np.average((np.asarray(y)-p)**2,weights=w))}

def tune(train,test,name,grid,seed,weighted,k=5,restricted=False):
 folds=P.splits(train,k,'cluster',seed+1); cached=[cache_transform(train.iloc[a],train.iloc[b]) for a,b in folds]; outer_cache=cache_transform(train,test); rows=[]; cand=[]; fits=0
 for i,pa in enumerate(grid):
  t=time.monotonic(); ip=np.full(len(train),np.nan); success=0
  try:
   for (a,b),cache in zip(folds,cached):
    fits+=1; ip[b]=cache_predict(cache,name,pa,seed,weighted); success+=1
   sc=P.brier(train.y.to_numpy(),ip,train.w.to_numpy()); cand.append((sc,i,pa)); rows.append(dict(candidate=i,parameters=json.dumps(pa,sort_keys=True),inner_brier=sc,inner_fits=success,seconds=time.monotonic()-t,status='success'))
  except Exception as e: rows.append(dict(candidate=i,parameters=json.dumps(pa,sort_keys=True),inner_fits=success,seconds=time.monotonic()-t,status='failed',error=str(e)))
 if not cand: raise RuntimeError('all candidates failed')
 out={}; selected=[]; refits={}
 for tag,limit in [('expanded',len(grid)),('original',min(6,len(grid)))] if restricted else [('selected',len(grid))]:
  for sc,i,pa in sorted(cand,key=lambda x:(x[0],x[1])):
   if i>=limit: continue
   try:
    if i not in refits:
     fits+=1; refits[i]=cache_predict(outer_cache,name,pa,seed,weighted)
    out[tag]=refits[i]; selected.append(dict(search=tag,candidate=i,inner_brier=sc,parameters=json.dumps(pa,sort_keys=True))); break
   except Exception as e: rows.append(dict(candidate=i,parameters=json.dumps(pa,sort_keys=True),status='refit_failed',error=str(e)))
  else: raise RuntimeError('all outer refits failed')
 return out,rows,selected,fits

def expanded(job):
 outcome,name,weighted,j=job; d=D[outcome]; tr,te=P.splits(d,5,'cluster',42)[j]; train=d.iloc[tr].reset_index(drop=True); test=d.iloc[te]; t=time.monotonic()
 p,trace,sel,fits=tune(train,test,name,GRID[name],42+j,weighted,restricted=True)
 np.savez_compressed(CACHE/f'exp_{outcome}_{name}_{int(weighted)}_{j}.npz',te=te,**p)
 return dict(outcome=outcome,model=name,weighted=weighted,fold=j,fits=fits,seconds=time.monotonic()-t,trace=trace,selected=sel)

def learning(job):
 outcome,name,j,rep=job; d=D[outcome]; tr,te=P.splits(d,5,'cluster',42)[j]; train=d.iloc[tr].reset_index(drop=True); test=d.iloc[te]
 rng=np.random.default_rng(np.random.SeedSequence([15388,j,rep])); ranks={s:rng.permutation(g.psu.unique()) for s,g in train.groupby('stratum',sort=True)}; rows=[]; preds={}
 for f in [.25,.5,.75,1.]:
  if f==1. and rep!=0: continue
  ps=np.concatenate([a[:max(1,int(np.ceil(len(a)*f)))] for a in ranks.values()]); sub=train[train.psu.isin(ps)]; assert not set(sub.psu)&set(test.psu)
  for weighted in [False,True]:
   t=time.monotonic(); key=f'{f}_{int(weighted)}'; row=dict(fraction=f,weighted=weighted,n_train=len(sub),psus=sub.psu.nunique(),cases=int(sub.y.sum()),kish_n=float(sub.w.sum()**2/(sub.w**2).sum()))
   try:
    pp=P.fit_predict(sub,test,name,FIXED[name],42+j,weighted,True); preds[key]=pp; row.update(status='success',**metric(test.y,pp,test.w))
   except Exception as e: row.update(status='failed',error=str(e))
   rows.append(dict(**row,seconds=time.monotonic()-t))
 np.savez_compressed(CACHE/f'lc_{outcome}_{name}_{j}_{rep}.npz',te=te,**preds)
 return dict(outcome=outcome,model=name,fold=j,rep=rep,rows=rows)

def boot(job):
 outcome,name,r=job; base=D[outcome]; rng=np.random.default_rng(np.random.SeedSequence([7451,r])); mult=np.zeros(len(base),int); scale=np.ones(len(base))
 for _,g in base.groupby('stratum',sort=True):
  ps=np.unique(g.psu); n=len(ps); count=rng.multinomial(n-1,np.ones(n)/n) if n>1 else np.ones(1,int); mult[g.index]=count[np.searchsorted(ps,g.psu)]; scale[g.index]=n/(n-1) if n>1 else 1.
 idx=np.repeat(np.arange(len(base)),mult); d=base.iloc[idx].copy().reset_index(drop=True); d.w=d.w.to_numpy()*scale[idx]; pred={}; trace=[]; fits=0; t=time.monotonic(); folds=P.splits(d,5,'cluster',42)
 for weighted in [False,True]:
  p=np.full(len(d),np.nan)
  for j,(tr,te) in enumerate(folds):
   train=d.iloc[tr].reset_index(drop=True); test=d.iloc[te]; assert not set(train.psu)&set(test.psu)
   if name=='LR':
    fits+=1; p[te]=P.fit_predict(train,test,name,{},42+j,weighted,True); trace.append(dict(weighted=weighted,fold=j,candidate=0,parameters='{}',inner_brier=None,inner_fits=0))
   else:
    pp,rr,ss,n=tune(train,test,name,P.GRID[name],42+j,weighted); fits+=n; p[te]=pp['selected']; trace.extend(dict(weighted=weighted,fold=j,**v) for v in rr); trace.extend(dict(weighted=weighted,fold=j,status='selected',**v) for v in ss)
  pred[weighted]=metric(d.y,p,d.w)
 return dict(outcome=outcome,model=name,replicate=r,n=len(d),unique_psus=d.psu.nunique(),fits=fits,seconds=time.monotonic()-t,unweighted=pred[False],weighted=pred[True],trace=trace)

def sim_population(rng,sd,inf,rich):
 from scipy.special import expit
 m,b=120,40; c=rng.normal(size=m); u=rng.normal(size=m); cc=np.repeat(c,b); uu=np.repeat(u,b); z=rng.normal(size=m*b); x=.3*cc+np.sqrt(.91)*rng.normal(size=m*b)
 y=rng.binomial(1,expit(-1.5+.8*x+.6*z+.45*cc+.45*x*z+sd*uu)); p1=np.clip(expit(.6+c),.15,.9) if inf else np.full(m,.65); p2=np.clip(expit(.3+.8*x+.8*z),.1,.9) if inf else np.full(m*b,.55)
 ps=np.repeat(np.arange(m),b); selected=np.repeat(rng.random(m)<p1,b)&(rng.random(m*b)<p2); pi=np.repeat(p1,b)*p2
 return np.c_[x,z,cc,x*z] if rich else x[:,None],y,ps,selected,1/pi

def sim_fit(name,x,y,w,xt,seed):
 if name=='LR': m=LogisticRegression(penalty=None,max_iter=2000,tol=1e-8)
 elif name=='EN': m=LogisticRegression(penalty='elasticnet',solver='saga',C=.1,l1_ratio=.5,max_iter=3000,tol=1e-5,random_state=seed)
 elif name=='RF': m=RandomForestClassifier(n_estimators=60,max_depth=5,min_samples_leaf=10,max_features=1.,n_jobs=1,random_state=seed)
 else: m=XGBClassifier(n_estimators=80,max_depth=2,learning_rate=.05,reg_lambda=5.,n_jobs=1,tree_method='hist',random_state=seed,eval_metric='logloss')
 with warnings.catch_warnings(record=True) as ww:
  warnings.simplefilter('always',ConvergenceWarning); m.fit(x,y,sample_weight=w/w.mean() if w is not None else None)
 if any(issubclass(v.category,ConvergenceWarning) for v in ww):
  # Numerical recovery only: same objective, data, seed and tolerance, increased iterations.
  SIM_RETRIES.append(dict(model=name,seed=seed,old_max_iter=m.max_iter,new_max_iter=30000))
  m.set_params(max_iter=30000)
  with warnings.catch_warnings(record=True) as ww2:
   warnings.simplefilter('always',ConvergenceWarning); m.fit(x,y,sample_weight=w/w.mean() if w is not None else None)
  if any(issubclass(v.category,ConvergenceWarning) for v in ww2): raise RuntimeError('simulation nonconvergence after retry')
 return m.predict_proba(xt)[:,1]

def simulation(job):
 SIM_RETRIES.clear(); sid,sd,inf,rich,r=job; rng=np.random.default_rng(np.random.SeedSequence([20261216,sid,r])); x,y,ps,s,w=sim_population(rng,sd,inf,rich); xt,yt,pst,_,_=sim_population(rng,sd,inf,rich)
 x=x[s]; y=y[s]; ps=ps[s]; w=w[s]; k=3; rows=[]; fits=0
 ptfold=rng.permutation(120)%k; tf=ptfold[pst]; groupmap={p:j%k for j,p in enumerate(rng.permutation(np.unique(ps)))}; gfold=np.array([groupmap[p] for p in ps]); cv={'individual':list(StratifiedKFold(k,shuffle=True,random_state=r+314).split(x,y)),'cluster':[(np.where(gfold!=j)[0],np.where(gfold==j)[0]) for j in range(k)]}
 for name,kind,weighted in itertools.product(MODELS,cv,[False,True]):
  p=np.full(len(y),np.nan); pt=np.full(len(yt),np.nan); overlap=0
  for j,(a,b) in enumerate(cv[kind]):
   overlap+=np.isin(ps[b],ps[a]).sum(); assert kind!='cluster' or not set(ps[a])&set(ps[b]); assert len(np.unique(y[a]))==2
   scaler=StandardScaler().fit(x[a]); xx=scaler.transform(x[a]); test=scaler.transform(np.r_[x[b],xt[tf==j]])
   pred=sim_fit(name,xx,y[a],w[a] if weighted else None,test,314+r+j); fits+=1; p[b]=pred[:len(b)]; pt[tf==j]=pred[len(b):]
  truth=metric(yt,pt)
  for ew in [False,True]:
   est=metric(y,p,w if ew else None); rows.append(dict(scenario=sid,cluster_sd=sd,unequal_sampling=inf,rich_predictors=rich,replicate=r,model=name,validation=kind,weighted_training=weighted,weighted_evaluation=ew,n=len(y),overlap=overlap/len(y),**{'true_'+k:v for k,v in truth.items()},**{'estimated_'+k:v for k,v in est.items()}))
 return dict(scenario=sid,replicate=r,fits=fits,rows=rows,numerical_retries=list(SIM_RETRIES))

FUN={'expanded':expanded,'learning':learning,'bootstrap':boot,'simulation':simulation}
def safe_job(payload):
 mode,job=payload
 try: return dict(status='success',job=job,**FUN[mode](job))
 except Exception as e: return dict(status='failed',job=job,error=str(e),traceback=traceback.format_exc())
def main():
 a=argparse.ArgumentParser(); a.add_argument('mode',choices=FUN); a.add_argument('--archive'); a.add_argument('--out',type=Path,required=True); a.add_argument('--cache',required=True); a.add_argument('--workers',type=int,default=4); a.add_argument('--replicates',type=int,default=50); a.add_argument('--models',nargs='+',default=MODELS); a.add_argument('--outcomes',nargs='+',default=OUTCOMES); args=a.parse_args(); args.out.mkdir(exist_ok=True,parents=True); mode=args.mode
 if mode=='expanded': jobs=list(itertools.product(args.outcomes,[n for n in args.models if n in GRID],[False,True],range(5)))
 elif mode=='learning': jobs=list(itertools.product(args.outcomes,args.models,range(5),range(3)))
 elif mode=='bootstrap': jobs=list(itertools.product(args.outcomes,args.models,range(args.replicates)))
 else: jobs=[(sid,sd,inf,rich,r) for r in range(args.replicates) for sid,(sd,inf,rich) in enumerate(itertools.product([0.,.8],[False,True],[False,True]),1)]
 path=args.out/(mode+'_jobs.jsonl'); completed=set()
 if path.exists():
  for line in path.read_text().splitlines(): completed.add(tuple(json.loads(line)['job']))
 jobs=[j for j in jobs if j not in completed]; print(mode,'remaining',len(jobs),flush=True)
 with ProcessPoolExecutor(max_workers=args.workers,initializer=init,initargs=(args.archive if mode!='simulation' else None,args.cache)) as pool,path.open('a',buffering=1) as fp:
  fs={pool.submit(safe_job,(mode,j)):j for j in jobs}
  for i,f in enumerate(as_completed(fs),1):
   v=f.result(); fp.write(json.dumps(v,allow_nan=False)+'\n'); print(mode,i,'/',len(jobs),v['job'],v['status'],flush=True)
if __name__=='__main__': main()
