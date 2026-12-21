"""Synthetic checks only; no real DHS data. Run from extracted project root:
PYTHONPATH=code python tests/test_frame_and_leakage.py
"""
import tempfile,zipfile
from pathlib import Path
import numpy as np,pandas as pd
import paper01_pipeline as p
import run_missingness_nonresponse as m

def require_raises(f):
    try:f()
    except RuntimeError:return
    raise AssertionError('Expected rejection')

def check_frame():
    # Tiny synthetic PR/KR recode-like fixture. Use actual original prepare reader.
    rows=[]; kr=[]
    for i in range(36):
        for is_mom in [False,True]:
            rec={c:np.nan for c in p.PR}
            rec.update(hv001=1+i//3,hv002=i+1,hvidx=2 if is_mom else 1,
                       hv005=1000000+i*1000,hv021=1+i//3,hv022=1+i//12,hv023=1+i//12,hv103=1,hv042=1,
                       hv104=2 if is_mom else (i%2+1),hv105=28 if is_mom else 2,hv025=1+i%2,hv024=1+i//12,hv270=1+i%5,hv009=4,hv201=11,hv205=11)
            if not is_mom:rec.update(hc1=24+i%12,hc55=1 if i%9==0 else 0,hc57=4 if i%2 else 2,hc70=9999 if i%10==0 else (-250 if i%2 else -100),hc27=i%2+1,hc68=1,hv112=2)
            rows.append(rec)
        kr.append(dict(v001=1+i//3,v002=i+1,v003=2,b16=1,b5=1,b4=i%2+1,b19=24+i%12,h11=i%2,h22=i%2,bord=2))
    raw=pd.DataFrame(rows);k=pd.DataFrame(kr)
    with tempfile.TemporaryDirectory() as tmp:
        tmp=Path(tmp);raw.to_stata(tmp/'GHPR8CFL.DTA',write_index=False);k.to_stata(tmp/'GHKR8CFL.DTA',write_index=False)
        with zipfile.ZipFile(tmp/'fixture.zip','w') as z:
            for fn in ['GHPR8CFL.DTA','GHKR8CFL.DTA']:z.write(tmp/fn,fn)
        d,_,_,_=p.prepare(tmp/'fixture.zip');f,a=m.reconstruct(raw,d)
        assert a.eligible_n.tolist()==[36,36] and a.measured_n.tolist()==[32,32]
        assert a.measured_sample_alignment_pass.all()
        assert not a.final_report_frame_match.any()
        bad={n:t.copy() for n,t in d.items()};bad['anaemia'].loc[0,'y']=1-bad['anaemia'].loc[0,'y']
        _,bad_audit=m.reconstruct(raw,bad);assert not bad_audit.measured_sample_alignment_pass.all()
        wrong=raw.copy();wrong.loc[2,'hv042']=0
        _,bad_audit=m.reconstruct(wrong,d);assert (bad_audit.measured_outside_frame>0).any() and not bad_audit.measured_sample_alignment_pass.all()

def check_leakage():
    d,frames,_=m.synthetic();d=d['synthetic'];f=frames['synthetic']
    outer=p.splits(d,3,'cluster',42);tr,te=outer[0];train=d.iloc[tr];test=d.iloc[te].copy()
    for v in m.VARIANTS:
        for w in [False,True]:
            pp,dim=m.fit_predict(train,test,'LR',{},42,w,v)
            changed=test.copy();changed.y=1-test.y
            pr,dim2=m.fit_predict(train,changed,'LR',{},42,w,v)
            assert np.array_equal(pp,pr) and dim==dim2
            # Perturb another held-out row; first row preprocessing/prediction unchanged.
            changed=test.copy();changed.iloc[1:,changed.columns.get_loc('maternal_age')]=9000
            pr,_=m.fit_predict(train,changed,'LR',{},42,w,v)
            assert abs(pp[0]-pr[0])<1e-12
            if v=='base':assert np.array_equal(pp,p.fit_predict(train,test,'LR',{},42,w,True))
    # Propensity fold assignment uses original outcome model fold membership.
    weights,diag,tails,logs=m.response_weights('synthetic',d,f,outer)
    assert all(r['outer_psu_overlap']==0 for r in logs)
    for name in ['floor_05','floor_10']:assert (weights[name]>=weights['design']).all()
    assert (weights['floor_05']>=weights['floor_10']).all()
    assert (weights['floor_05']/weights['design']<=20+1e-12).all()
    assert (weights['floor_10']/weights['design']<=10+1e-12).all()
    assert [x['evaluation'] for x in tails]==['floor_05','floor_10']
    assert len(m.coefficients())==13

if __name__=='__main__':
    check_frame();check_leakage();print('Synthetic frame alignment, frame rejection, preprocessing leakage and response-weight bound tests passed.')
