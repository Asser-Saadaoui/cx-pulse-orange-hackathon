# where does the model lose points? counts and rates only, groups of 200+ customers
import numpy as np, pandas as pd, sys; from sklearn.metrics import average_precision_score as AP
from sklearn.tree import DecisionTreeRegressor, export_text
pd.set_option('display.width',180,'display.max_rows',200,'display.max_columns',30)
f=pd.read_pickle('tables/study.pkl'); oof=pd.read_pickle('tables/t1_v5_oof.pkl'); f=f.loc[oof.index]; f['p']=oof[[c for c in oof if c in('lgbm','xgboost','catboost + identities')]].mean(axis=1)
def fix(p,y):                      # shift the probabilities so that their total is the real number of churners
    l=np.log(p/(1-p)); a,b=-5,5
    for _ in range(50):
        m=(a+b)/2; a,b=(m,b) if (1/(1+np.exp(-(l+m)))).sum()<y.sum() else (a,m)
    return 1/(1+np.exp(-(l+m)))
for mob,name in ((1,'MOBILE'),(0,'MAXBOX')):
    d=f[(f.is_mobile==mob)&(f.at_risk==1)].copy(); y=d.target; d['p']=fix(d.p.clip(1e-5,1-1e-5),y); d=d.sort_values('p',ascending=False); y=d.target; n=int(y.sum())
    print(f'\n######## {name}: {len(d):,} at risk, {n:,} churners, AP {AP(y,d.p):.4f}')
    cuts=[int(n*k) for k in (.25,.5,1,1.5,2,3,5,10)]; print(pd.DataFrame({'top':cuts,'right %':[round(y[:c].mean()*100,1) for c in cuts],'churners found %':[round(y[:c].sum()/n*100,1) for c in cuts]}).to_string(index=False))
    d['rank']=np.arange(len(d))/len(d); d['caught']=np.arange(len(d))<n
    def seg(v,title):
        g=pd.DataFrame({'g':np.asarray(v),'y':y.to_numpy(),'p':d.p.to_numpy(),'c':(y.eq(1)&d.caught).to_numpy()}).groupby('g',observed=True)
        s=g.agg(customers=('y','size'),churners=('y','sum'),predicted=('p','sum'),found=('c','sum')); s['z']=(s.churners-s.predicted)/np.sqrt(g.p.apply(lambda q:(q*(1-q)).sum()))
        s=s[s.customers>=200]
        if len(s)<2: return
        s['real/predicted']=(s.churners/s.predicted).round(2); s['found %']=(s.found/s.churners*100).round(0); print('\n--',title); print(s[['customers','churners','real/predicted','z','found %']].round({'z':1}).astype({'churners':int}).head(16).to_string())
    q=lambda c,k=6: pd.qcut(d[c],k,duplicates='drop').astype(str).where(d[c].notna(),'empty')
    for c,ti in (('new_summer_line','summer lines'),('new_start_month','start month in 2026 (0 = before)'),('new_summer_active','months active June-August'),('new_spring_active','months active January-May'),('new_since_topup','months since last top-up'),('new_since_data','months since last data'),('new_since_out','months since last outgoing call'),('new_use','types of use in September'),('new_sites','number of home sites since January'),('new_govs','number of governorates'),('new_reason','last contact reason, August-September'),('contract_status','status'),('type_offre','type of offer'),('offer_name','offer'),('prgname','customer group'),('entity_type_name','type of shop'),('localisation','governorate')):
        seg(d[c].astype(str) if d[c].dtype!=float else d[c].fillna(-1),ti)
    for c in ('life_time','total_usage_data','total_in','incoming_contacts','total_recharge','s_rate_all','v3_active_streak','rec_days_since'): seg(q(c),c)
    late=d[(y==1)&(d['rank']>.3)]; early=d[(y==1)&d.caught]; stay=d[(y==0)&d.caught]; rest=d[y==0]
    num=[c for c in d.select_dtypes('number') if c not in('target','p','rank','caught','M','is_mobile','at_risk') and d[c].nunique()>2]
    r=d[num].rank(pct=True); t=pd.DataFrame({'missed churners':r.loc[late.index].mean(),'found churners':r.loc[early.index].mean(),'false alarms':r.loc[stay.index].mean(),'all stayers':r.loc[rest.index].mean()})*100
    print(f'\nmissed = churners ranked below the top 30 %: {len(late):,} of {n:,} | false alarms: {len(stay):,}. Average position (0-100):')
    print('missed vs stayers, biggest gaps:'); print(t.assign(gap=t['missed churners']-t['all stayers']).sort_values('gap',key=abs,ascending=False).head(12).round(0).to_string())
    print('false alarms vs found churners, biggest gaps:'); print(t.assign(gap=t['false alarms']-t['found churners']).sort_values('gap',key=abs,ascending=False).head(12).round(0).to_string())
    # is something left? a small tree learns the errors on one half of the customers, and is checked on the other half
    X=d[num].fillna(-1); half=np.random.default_rng(0).random(len(d))<.5; e=(y-d.p); tree=DecisionTreeRegressor(max_depth=3,min_samples_leaf=600,random_state=0).fit(X[half],e[half])
    leaf=tree.apply(X); k=pd.DataFrame({'leaf':leaf,'e':e.to_numpy()*100,'h':half}); print('\nerrors by group (points of %): learned half vs check half'); print(k.pivot_table(index='leaf',columns='h',values='e',aggfunc=['mean','size']).round(2).to_string()); print(export_text(tree,feature_names=num,decimals=2)[:1800])
