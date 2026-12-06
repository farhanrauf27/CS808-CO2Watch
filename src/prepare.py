import json
import pandas as pd
try:
    from .config import *
except ImportError:
    from config import *

def prepare():
    raw=pd.read_csv(RAW,parse_dates=['date'])
    assert raw.date.is_unique and raw.date.notna().all()
    assert raw.co2.dropna().between(200,600).all()
    d=raw.set_index('date').sort_index().asfreq('W-SAT')
    d['lag1']=d.co2.shift(1); d['lag2']=d.co2.shift(2); d['lag52']=d.co2.shift(52)
    d['roll4']=d.co2.rolling(4,min_periods=4).mean()
    d['change']=d.co2-d.lag1
    d['season']=((d.index.month%12)//3).map({0:'winter',1:'spring',2:'summer',3:'autumn'})
    future=d.co2.shift(-1)
    d['target']= (future>d.co2).where(future.notna() & d.co2.notna())
    d['target_date']=d.index+pd.Timedelta(days=7)
    d=d.reset_index()
    d['split']='test'
    d.loc[d.date<'1992-01-01','split']='validation'
    d.loc[d.date<'1984-01-01','split']='train'
    # Purge rows whose next-week outcome crosses a split boundary.
    boundary=((d.date<'1984-01-01') & (d.target_date>='1984-01-01')) | ((d.date<'1992-01-01') & (d.target_date>='1992-01-01'))
    eligible=d.target.notna() & ~boundary
    OUT.mkdir(exist_ok=True)
    d.to_csv(OUT/'health.csv',index=False)
    f=d.loc[eligible].copy(); f.target=f.target.astype(int)
    f.to_csv(OUT/'features.csv',index=False)
    log={'raw_rows':len(raw),'calendar_rows':len(d),'inserted_weeks':len(d)-len(raw),'missing_co2':int(d.co2.isna().sum()),'unknown_target':int(d.target.isna().sum()),'purged_known_target':int((boundary & d.target.notna()).sum()),'prepared_rows':len(f)}
    (OUT/'prep_reconciliation.json').write_text(json.dumps(log,indent=2)); print(log)
if __name__=='__main__': prepare()
