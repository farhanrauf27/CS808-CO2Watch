import pandas as pd
import numpy as np
import joblib,json,hashlib
from src.config import *

def data(): return pd.read_csv(OUT/'features.csv',parse_dates=['date','target_date'])
def test_schema():
    d=data(); assert set(FEATURES+['target','date','split']).issubset(d.columns); assert all(pd.api.types.is_numeric_dtype(d[x]) for x in NUM); assert set(d.target)=={0,1}
def test_keys_bounds():
    d=data(); assert d.date.is_unique; assert d.co2.between(200,600).all(); assert (d.target_date-d.date).eq(pd.Timedelta(days=7)).all()
def test_reconciliation():
    r=json.loads((OUT/'prep_reconciliation.json').read_text()); assert r['calendar_rows']==r['raw_rows']+r['inserted_weeks']; assert r['calendar_rows']==r['unknown_target']+r['purged_known_target']+r['prepared_rows']==r['unknown_target']+r['purged_known_target']+len(data())
def test_split():
    d=data(); a,b,c=[d[d.split==s] for s in ['train','validation','test']]; assert a.target_date.max()<b.date.min(); assert b.target_date.max()<c.date.min()
def test_lags_and_target():
    h=pd.read_csv(OUT/'health.csv'); np.testing.assert_allclose(h.lag1,h.co2.shift(1),equal_nan=True); np.testing.assert_allclose(h.roll4,h.co2.rolling(4,min_periods=4).mean(),equal_nan=True); valid=h.target.notna(); assert (h.loc[valid,'target'].astype(bool)==(h.co2.shift(-1)>h.co2)[valid]).all()
def test_model_smoke():
    m=joblib.load(OUT/'model_bundle.joblib')['pipeline']; x=data()[FEATURES].head(3).copy(); x.loc[x.index[0],'lag1']=np.nan; x.loc[x.index[1],'season']='unknown'; p=m.predict_proba(x); assert p.shape==(3,2); assert np.isfinite(p).all() and ((p>=0)&(p<=1)).all(); np.testing.assert_allclose(p.sum(axis=1),1)
def test_train_only():
    d=data(); a=d[d.split=='train']; m=joblib.load(OUT/'model_bundle.joblib')['pipeline']; np.testing.assert_allclose(m.named_steps['prep'].named_transformers_['num'].named_steps['impute'].statistics_,a[NUM].median()); log=json.loads((OUT/'experiment_log.json').read_text()); assert log['raw_sha256']==hashlib.sha256(RAW.read_bytes()).hexdigest()
