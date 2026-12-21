"""Exact reuse of fold-local preprocessing across candidate settings. Only tunable models."""
import numpy as np,warnings
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.exceptions import ConvergenceWarning
import paper01_pipeline as P

def transform(train,test):
 keep=[c for c in P.FEATURES if train[c].isna().mean()<=.4 and train[c].nunique(dropna=True)>1]
 num=[c for c in P.NUM if c in keep]; cat=[c for c in P.CAT if c in keep]
 prep=ColumnTransformer([('num',Pipeline([('imp',SimpleImputer(strategy='median')),('scale',StandardScaler())]),num),('cat',Pipeline([('imp',SimpleImputer(strategy='most_frequent')),('encode',OneHotEncoder(handle_unknown='infrequent_if_exist',min_frequency=10,drop='first',sparse_output=False))]),cat)])
 x=prep.fit_transform(train[keep]); xt=prep.transform(test[keep]); return x,xt,train.y.to_numpy(),train.w.to_numpy()
def predict(cache,name,par,seed,weighted):
 assert name!='LR'; x,xt,y,w=cache; clf=P.model(name,par,seed); kw={'sample_weight':w/w.mean()} if weighted else {}
 with warnings.catch_warnings(record=True) as warns:
  warnings.simplefilter('always',ConvergenceWarning); clf.fit(x,y,**kw)
 if any(issubclass(t.category,ConvergenceWarning) for t in warns): raise RuntimeError('Model did not converge')
 p=clf.predict_proba(xt)[:,1]
 if not np.isfinite(p).all(): raise RuntimeError('Non-finite predictions')
 return p
