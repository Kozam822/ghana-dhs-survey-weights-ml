"""Paired fixed-prediction vs full-refit bootstrap on identical replicate weights; aggregate only."""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']: os.environ[k]='1'
import argparse,json,itertools
from pathlib import Path
import numpy as np,pandas as pd
import paper01_pipeline as P
from advanced import metric

def main():
 a=argparse.ArgumentParser(); a.add_argument('--out',type=Path,required=True); a.add_argument('--archive',required=True); a.add_argument('--selection-log',type=Path,required=True); a.add_argument('--primary',type=Path,required=True); args=a.parse_args(); dsets=P.prepare(args.archive)[0]; log=pd.read_csv(args.selection_log); prim=pd.read_csv(args.primary); rows=[]; reproduction=[]
 b=pd.read_csv(args.out/'refit_bootstrap_replicates.csv');
 for (outcome,name),g in b.groupby(['outcome','model']):
  d=dsets[outcome]; preds={}
  for w in [False,True]:
   p=np.full(len(d),np.nan); ls=log[(log.outcome==outcome)&(log.model==name)&(log.weighted==w)]
   for j,(tr,te) in enumerate(P.splits(d,5,'cluster',42)):
    par=json.loads(ls[ls.fold==j].iloc[0].parameters); p[te]=P.fit_predict(d.iloc[tr],d.iloc[te],name,par,42+j,w,True)
   preds[w]=p; met=metric(d.y,p,d.w); old=prim[(prim.outcome==outcome)&(prim.model==name)&(prim.configuration==('E8' if w else 'E6'))].iloc[0]; err=max(abs(met[k]-old[k]) for k in met); assert err<1e-10; reproduction.append(dict(outcome=outcome,model=name,weighted=w,max_abs_error=err))
  for _,r in g.iterrows():
   rng=np.random.default_rng(np.random.SeedSequence([7451,int(r.replicate)])); mult=P.replicate_weights(d,rng); w=d.w.to_numpy()*mult; m={arm:metric(d.y,p,w) for arm,p in preds.items()}
   for k in ['auroc','brier']:
    delta=m[True][k]-m[False][k]; rows.append(dict(outcome=outcome,model=name,replicate=r.replicate,metric=k,fixed_delta=delta,refit_delta=r['delta_'+k],difference_refit_minus_fixed=r['delta_'+k]-delta))
 df=pd.DataFrame(rows); df.to_csv(args.out/'refit_vs_fixed_replicates.csv',index=False); pd.DataFrame(reproduction).to_csv(args.out/'bootstrap_reproduction.csv',index=False)
 df.groupby(['outcome','model','metric']).agg(replicates=('replicate','count'),mean_fixed=('fixed_delta','mean'),sd_fixed=('fixed_delta','std'),mean_refit=('refit_delta','mean'),sd_refit=('refit_delta','std'),mean_difference=('difference_refit_minus_fixed','mean')).reset_index().to_csv(args.out/'refit_vs_fixed_summary.csv',index=False)
if __name__=='__main__': main()
