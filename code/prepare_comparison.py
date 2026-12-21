"""Prepare inputs to bootstrap_compare from a fresh primary run and refits."""
import argparse
import json
from pathlib import Path
import pandas as pd

def prepare(primary, refits, reps):
    fits = pd.read_csv(primary / "fit_log.csv")
    keep = fits.query("variant == 'primary' and outer == 'cluster' and inner == 'cluster' and status == 'selected'")
    keys = ['outcome','model','weighted','fold']
    if keep.duplicated(keys).any() or keep.empty:
        raise ValueError('Ambiguous or missing selected folds')
    rows = []
    for line in (refits / 'bootstrap_jobs.jsonl').read_text().splitlines():
        job = json.loads(line)
        if job['status'] != 'success':
            raise ValueError('Failed refit. Inspect job log before proceeding.')
        row = {k:job[k] for k in ['outcome','model','replicate']}
        for metric in ['auroc','brier']:
            row['delta_'+metric] = job['weighted'][metric] - job['unweighted'][metric]
        rows.append(row)
    df = pd.DataFrame(rows)
    if df.empty or df.duplicated(['outcome','model','replicate']).any():
        raise ValueError('Missing or repeated jobs')
    pairs = set(zip(keep.outcome, keep.model))
    if pairs != set(zip(df.outcome, df.model)):
        raise ValueError('Primary and refit model sets differ')
    for key, group in df.groupby(['outcome','model']):
        if set(group.replicate) != set(range(reps)):
            raise ValueError(f'Incomplete refit series {key}')
    keep.to_csv(refits/'selection.csv',index=False)
    df.to_csv(refits/'refit_bootstrap_replicates.csv',index=False)

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('primary',type=Path)
    p.add_argument('refits',type=Path)
    p.add_argument('--reps',type=int,default=100)
    a = p.parse_args()
    prepare(a.primary,a.refits,a.reps)
