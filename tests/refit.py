import json
import tempfile
from pathlib import Path
import advanced
from prepare_comparison import prepare
import paper01_pipeline as p
import pandas as pd
advanced.D=p.synthetic()
with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp)
    rows=[]
    for w in [True,False]:
        for j in range(5):
            rows.append(dict(outcome='synthetic',variant='primary',outer='cluster',inner='cluster',model='LR',weighted=w,fold=j,status='selected',parameters='{}'))
    pd.DataFrame(rows).to_csv(root/'fit_log.csv',index=False)
    job=advanced.safe_job(('bootstrap',('synthetic','LR',0)))
    assert job['status']=='success',job.get('error')
    (root/'bootstrap_jobs.jsonl').write_text(json.dumps(job)+'\n')
    prepare(root,root,1)
    assert len(pd.read_csv(root/'selection.csv'))==10
    assert len(pd.read_csv(root/'refit_bootstrap_replicates.csv'))==1
print('Synthetic LR refit and comparison input checks passed')
