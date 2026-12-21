"""Post-registration Paper 1 calibration comparison. No person-level exports."""
import numpy as np
from scipy.special import logit, expit
from scipy.optimize import brentq, minimize, root
ARMS={'A':(False,'none'),'B':(True,'none'),'C':(False,'weighted_intercept'),'D':(False,'weighted_intercept_slope'),'E':(False,'unweighted_intercept_slope'),'F':(True,'weighted_intercept_slope')}
def logits(p):return logit(np.clip(p,1e-6,1-1e-6))
PAPER1_ARMS={a:ARMS[a] for a in ('A','B','C','D')}
def fit_cal(y,p,w,slope,audit=None):
    if audit is not None:audit.update(solver='brentq' if not slope else 'L-BFGS-B',fallback_used=False)
    y=np.asarray(y,float); z=logits(p); w=np.asarray(w,float); w=w/w.sum()
    if np.unique(y).size!=2 or not np.isfinite(z).all():raise ValueError('Calibration input invalid')
    a=brentq(lambda a: np.dot(w,expit(a+z)-y),-50,50)
    if not slope:return np.array([a,1.])
    if np.ptp(z)<1e-10:raise ValueError('Constant calibration predictions')
    def obj(v):
        u=v[0]+v[1]*z;return np.dot(w,np.logaddexp(0,u)-y*u)
    def grad(v):
        e=w*(expit(v[0]+v[1]*z)-y);return np.array([e.sum(),np.dot(e,z)])
    opt=minimize(obj,[a,1.],jac=grad,method='L-BFGS-B',options={'gtol':1e-9,'ftol':1e-12})
    v=opt.x
    # Numerical fallback solves the same weighted logistic score equations; no model/arm switching.
    if not opt.success or not np.isfinite(v).all() or np.max(np.abs(grad(v)))>1e-8:
        def jac(v):
            mu=expit(v[0]+v[1]*z);q=w*mu*(1-mu);return np.array([[q.sum(),np.dot(q,z)],[np.dot(q,z),np.dot(q,z*z)]])
        if audit is not None:audit.update(solver='root',fallback_used=True)
        sol=root(grad,[a,1.],jac=jac);v=sol.x
    if not np.isfinite(v).all() or np.max(np.abs(v))>=50 or np.max(np.abs(grad(v)))>1e-8:raise RuntimeError('Unstable calibration fit')
    return v

def apply_cal(p,v):return expit(v[0]+v[1]*logits(p))

def arms_for_fit(weighted,y,inner,outer,w,active_arms=PAPER1_ARMS,audit=None):
    result={};pars={}
    for arm,(fw,cal) in active_arms.items():
        if fw!=weighted:continue
        info={}
        if cal=='none':v=np.array([0.,1.]);out=outer.copy();info.update(solver='none',fallback_used=False)
        else:
            v=fit_cal(y,inner,w if cal.startswith('weighted') else np.ones(len(y)),cal.endswith('slope'),audit=info);out=apply_cal(outer,v)
        if audit is not None:audit[arm]=dict(**info,negative_slope=bool(v[1]<0))
        result[arm]=out;pars[arm]=v
    return result,pars
