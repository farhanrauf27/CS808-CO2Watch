import json, hashlib
from datetime import datetime, timezone
import pandas as pd
import numpy as np
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
try:
    from .config import *
except ImportError:
    from config import *

def metrics(y,p,t):
    z=p>=t
    return dict(accuracy=accuracy_score(y,z),balanced_accuracy=balanced_accuracy_score(y,z),precision=precision_score(y,z,zero_division=0),recall=recall_score(y,z,zero_division=0),f1=f1_score(y,z,zero_division=0),auc=roc_auc_score(y,p))

def pipeline(model):
    prep=ColumnTransformer([('num',Pipeline([('impute',SimpleImputer(strategy='median',add_indicator=True)),('scale',StandardScaler())]),NUM),('cat',Pipeline([('impute',SimpleImputer(strategy='most_frequent')),('encode',OneHotEncoder(handle_unknown='ignore'))]),CAT)])
    return Pipeline([('prep',prep),('model',model)])

def train():
    d=pd.read_csv(OUT/'features.csv'); a,b,c=[d[d.split==s] for s in ['train','validation','test']]
    log={'timestamp':datetime.now(timezone.utc).isoformat(),'raw_sha256':hashlib.sha256(RAW.read_bytes()).hexdigest(),'splits':{s:{'n':len(g),'start':g.date.min(),'end':g.date.max(),'last_target':g.target_date.max()} for s,g in d.groupby('split')},'models':{}}
    preds=[]
    for name,est in [('baseline',DummyClassifier(strategy='prior')),('forest',RandomForestClassifier(n_estimators=200,max_depth=6,min_samples_leaf=8,random_state=SEED,n_jobs=1))]:
        m=pipeline(est).fit(a[FEATURES],a.target)
        p=m.predict_proba(b[FEATURES])[:,1]
        t=0.5 if name=='baseline' else float(max(np.arange(.2,.81,.02),key=lambda x: (balanced_accuracy_score(b.target,p>=x),-abs(x-.5))))
        log['models'][name]={'parameters':est.get_params(),'threshold':t,'validation':metrics(b.target,p,t),'test':metrics(c.target,m.predict_proba(c[FEATURES])[:,1],t)}
        for g in [b,c]:
            q=g[['date','season','split','target']].copy(); q['probability']=m.predict_proba(g[FEATURES])[:,1]; q['model']=name; preds.append(q)
        if name=='forest': joblib.dump({'pipeline':m,'threshold':t,'features':FEATURES},OUT/'model_bundle.joblib')
    pd.concat(preds).to_csv(OUT/'predictions.csv',index=False)
    (OUT/'experiment_log.json').write_text(json.dumps(log,indent=2)); print(json.dumps(log,indent=2))
if __name__=='__main__': train()
