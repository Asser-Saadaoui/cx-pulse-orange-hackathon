# complaints, incidents, radio: link with churn, and what the model loses without them. Names, counts and scores only
import numpy as np, pandas as pd, lightgbm as lgb, warnings; warnings.filterwarnings('ignore')
from sklearn.metrics import average_precision_score as AP
from sklearn.model_selection import StratifiedKFold
f=pd.read_pickle('tables/study.pkl'); r=pd.read_pickle('tables/radio_site_month.pkl')
lv=r.index.get_level_values('m'); key=202609 if 202609 in set(lv) else sorted(set(lv))[-1]; print('radio months',sorted(set(lv))[:1],sorted(set(lv))[-1:],'used',key)
R=r.xs(key,level='m').reindex(f.id_site.astype(str).to_numpy()); R.index=f.index; RAD=list(R); f=pd.concat([f,R],axis=1); print('customers with radio data',round(f[RAD[0]].notna().mean()*100,1),'%')
y=f.target.astype(int); folds=list(StratifiedKFold(3,shuffle=True,random_state=0).split(f,f.is_mobile.astype(int).astype(str)+'_'+y.astype(str)))
REC=[c for c in f if c.startswith('rec_')]; INC=[c for c in ('out_1m','out_3m') if c in f]
ban=['target','is_mobile','at_risk','M']+[c for c in f if c.startswith(('id_','new_'))]; X=f.drop(columns=[c for c in ban if c in f]).copy()
for c in X.select_dtypes(exclude='number'): X[c]=X[c].astype('category').cat.codes.replace(-1,np.nan)
X=X.astype('float32').replace([np.inf,-np.inf],np.nan); base=[c for c in X if c not in REC+INC+RAD]; tot={}
for m,name in ((1,'MOBILE'),(0,'MAXBOX')):
    k=((f.is_mobile==m)&(f.at_risk==1)).to_numpy(); own=(f.is_mobile==m).to_numpy(); n=int(k.sum()); print(f'\n#### {name}: {n:,} at risk, churn {y[k].mean()*100:.2f} % | chance level of a correlation: +-{2/np.sqrt(n):.3f}')
    c=X.loc[k,[c for c in REC+INC+RAD if c!='rec_last_reason']].rank(pct=True).corrwith(y[k].astype(float)); print(c.round(3).dropna().to_string())
    for col in ('rec_1m','rec_3m','rec_technical_3m','rec_commercial_3m','rec_cancel_3m','rec_cancel_ever','out_1m','out_3m'):
        a=f.loc[k,col].fillna(0)>0
        if a.sum()>=50: print(f'  {col:18s} yes: {int(a.sum()):6,} customers, churn {y[k][a].mean()*100:5.2f} % | no: {y[k][~a].mean()*100:5.2f} %')
        else: print(f'  {col:18s} too few customers')
    for label,cols in {'BSS only':base,'BSS + complaints':base+REC,'BSS + incidents':base+INC,'BSS + radio':base+RAD,'BSS + all three':base+REC+INC+RAD,'complaints only':REC,'incidents only':INC,'radio only':RAD}.items():
        p=np.zeros(len(f))
        for tr,te in folds:
            a=np.intersect1d(tr,np.flatnonzero(k)); b=np.intersect1d(te,np.flatnonzero(k))
            for seed in (0,1,2): p[b]+=lgb.LGBMClassifier(n_estimators=250 if len(cols)>20 else 100,learning_rate=.03,num_leaves=15,min_child_samples=60,subsample=.8,subsample_freq=1,colsample_bytree=.4 if len(cols)>20 else .8,reg_lambda=10,n_jobs=2,random_state=seed,verbose=-1).fit(X.iloc[a][cols],y.iloc[a]).predict_proba(X.iloc[b][cols])[:,1]
        tot.setdefault(label,np.zeros(len(f)))[own]=p[own]; print(f'  MODEL {label:18s} {AP(y[own],p[own]):.4f}')
    print(f'  (random order among customers at risk: {y[k].mean():.4f})')
print('\nALL'); print(pd.Series({l:AP(y,p) for l,p in tot.items()}).round(4).to_string())
