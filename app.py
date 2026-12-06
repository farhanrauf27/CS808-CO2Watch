import json
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.metrics import confusion_matrix, precision_score, recall_score, balanced_accuracy_score
from src.config import *
st.set_page_config(page_title='CO₂Watch',page_icon='🌍',layout='wide')
st.title('CO₂Watch | Atmospheric trend laboratory')
st.caption('Historical Mauna Loa weekly observations • Next-week increase classification')
@st.cache_data
def load():
    return (pd.read_csv(OUT/'health.csv',parse_dates=['date']),pd.read_csv(OUT/'predictions.csv'),json.loads((OUT/'experiment_log.json').read_text()),json.loads((OUT/'prep_reconciliation.json').read_text()))
try:
    h,p,log,r=load(); bundle=joblib.load(OUT/'model_bundle.joblib')
except FileNotFoundError:
    st.error('Run python src/prepare.py and python src/train.py first.'); st.stop()
a,b,c,d=st.tabs(['Data health','Explore data','Decision lab','Live scoring'])
with a:
    st.subheader('Provenance and reconciliation')
    st.write('Public-domain Mauna Loa CO₂ observations, distributed by Statsmodels; Keeling and Whorf (2004). Weekly Saturday index, ppmv.')
    cols=st.columns(4)
    for col,k in zip(cols,['raw_rows','missing_co2','unknown_target','prepared_rows']): col.metric(k.replace('_',' ').title(),r[k])
    st.json(r)
    checks={'Unique weekly keys':h.date.is_unique,'Observed CO₂ within 200–600 ppm':h.co2.dropna().between(200,600).all(),'Reconciliation balances':r['calendar_rows']==r['prepared_rows']+r['unknown_target']+r['purged_known_target']}
    st.dataframe(pd.DataFrame({'Check':list(checks),'Status':['PASS' if x else 'FAIL' for x in checks.values()]}),hide_index=True)
    miss=h[NUM].isna().sum().rename('missing').reset_index(); st.plotly_chart(px.bar(miss,x='index',y='missing',title='Missing values by feature'),use_container_width=True)
with b:
    years=st.slider('Observation years',int(h.date.dt.year.min()),int(h.date.dt.year.max()),(int(h.date.dt.year.min()),int(h.date.dt.year.max())))
    seasons=st.multiselect('Seasons',sorted(h.season.unique()),default=sorted(h.season.unique()))
    q=h[h.date.dt.year.between(*years)&h.season.isin(seasons)]
    if q.empty: st.warning('No rows match filters.')
    else:
        x,y,z=st.columns(3); x.metric('Calendar weeks',len(q)); y.metric('Observed weeks',q.co2.count()); z.metric('Mean observed ppm',f'{q.co2.mean():.2f}' if q.co2.count() else 'N/A')
        st.plotly_chart(px.line(q,x='date',y='co2',title='Weekly concentration (gaps retained)'),use_container_width=True)
        st.plotly_chart(px.box(q,x='season',y='co2',title='Observed concentration by season'),use_container_width=True)
        q2=q.assign(year=q.date.dt.year,missing=q.co2.isna()).groupby('year').missing.agg(['sum','count']).reset_index(); q2['missing_pct']=100*q2['sum']/q2['count']; st.plotly_chart(px.bar(q2,x='year',y='missing_pct',hover_data=['sum','count'],title='Missing share of selected weeks (%)'),use_container_width=True)
with c:
    st.subheader('Frozen evaluation')
    st.dataframe(pd.DataFrame([{'model':n,'split':s,**v[s]} for n,v in log['models'].items() for s in ['validation','test']]),hide_index=True)
    st.caption('Threshold exploration uses validation only. Held-out test results above remain frozen.')
    t=st.slider('Validation decision threshold',0.0,1.0,float(round(bundle['threshold'],2)),.01)
    v=p[(p.model=='forest')&(p.split=='validation')].copy(); v['decision']=v.probability>=t
    m=confusion_matrix(v.target,v.decision,labels=[0,1]); x,y,z=st.columns(3); x.metric('Precision',f'{precision_score(v.target,v.decision,zero_division=0):.3f}'); y.metric('Recall',f'{recall_score(v.target,v.decision,zero_division=0):.3f}'); z.metric('Balanced accuracy',f'{balanced_accuracy_score(v.target,v.decision):.3f}')
    st.plotly_chart(px.imshow(m,text_auto=True,x=['No increase','Increase'],y=['No increase','Increase'],labels={'x':'Predicted','y':'Actual'},title='Validation confusion matrix'),use_container_width=True)
    st.write(f'Illustrative cost (FP=1, FN=2): {m[0,1]+2*m[1,0]} across {len(v)} validation weeks')
    test=p[(p.model=='forest')&(p.split=='test')].copy(); test['error']=(test.probability>=bundle['threshold'])!=test.target
    st.dataframe(test.groupby('season').error.agg(n='size',errors='sum',error_rate='mean').reset_index(),hide_index=True)
with d:
    st.subheader('What-if prediction using saved pipeline')
    st.caption('Enter observations available at the forecast origin. Missing historical readings are imputed using training statistics.')
    with st.form('score'):
        current=st.number_input('Current CO₂ ppm',value=370.0); l1=st.text_input('Previous week ppm (blank = missing)','369.5'); l2=st.text_input('Two weeks ago ppm','369.0'); l3=st.text_input('Three weeks ago ppm','368.5'); l52=st.text_input('52 weeks ago ppm','368.0'); season=st.selectbox('Season',['winter','spring','summer','autumn']); go=st.form_submit_button('Predict')
    if go:
        try:
            vals=[float(x) if x.strip() else np.nan for x in [l1,l2,l3,l52]]
            if not 200<=current<=600 or any(not np.isnan(x) and (not np.isfinite(x) or not 200<=x<=600) for x in vals): raise ValueError('All observed readings must be 200–600 ppm.')
            a1,a2,a3,a52=vals; row=pd.DataFrame([dict(co2=current,lag1=a1,lag2=a2,lag52=a52,roll4=np.mean([current,a1,a2,a3]),change=current-a1,season=season)])
            prob=bundle['pipeline'].predict_proba(row[FEATURES])[0,1]; st.metric('Estimated probability of increase',f'{prob:.1%}'); st.write('Decision: '+('Increase' if prob>=bundle['threshold'] else 'No increase')); st.caption(f"Frozen threshold: {bundle['threshold']:.2f}")
            if any(np.isnan(x) for x in vals): st.warning('Missing history: prediction may be less reliable.')
            if current>h.co2.max() or current<h.co2.min(): st.warning('Outside historical training product coverage; extrapolation unreliable.')
        except ValueError as e: st.error(str(e))
    st.warning('Educational historical model only. Not suitable for emissions compliance, current climate forecasting or policy decisions.')
