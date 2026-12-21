# September customers only, same hidden customers. Prints column names and scores only
import numpy as np, pandas as pd, lightgbm as lgb, warnings; warnings.filterwarnings('ignore')
from sklearn.metrics import average_precision_score as AP
from sklearn.model_selection import StratifiedKFold
f=pd.read_pickle('tables/study.pkl'); y=f.target.astype(int); folds=list(StratifiedKFold(3,shuffle=True,random_state=0).split(f,f.is_mobile.astype(int).astype(str)+'_'+y.astype(str)))
raw=[c for c in pd.read_pickle('tables/bss_2026.pkl').columns if c in f and c not in('churn','month','msisdn','is_mobile')]
X=f.drop(columns=['target','is_mobile','at_risk']+[c for c in f if c=='M' or c.startswith(('id_','new_'))]).copy()
for c in X.select_dtypes(exclude='number'): X[c]=X[c].astype('category').cat.codes.replace(-1,np.nan)
X=X.astype('float32').replace([np.inf,-np.inf],np.nan); num=set(f.select_dtypes('number').columns)
def corr(a,t): r=a.rank(pct=True); return r.corrwith(t.astype(float)).abs().fillna(0)          # Spearman-like: follows any rising or falling link
out={}
for m,name in ((1,'mobile'),(0,'MAXBOX')):
    k=((f.is_mobile==m)&(f.at_risk==1)).to_numpy(); own=((f.is_mobile==m)).to_numpy(); r=X[k].rank(pct=True); s=r.corrwith(y[k].astype(float)).fillna(0)
    R=[c for c in raw if c in num]; print(f'\n{name}: ORIGINAL columns, correlation with churn'); t=s[R].reindex(s[R].abs().sort_values(ascending=False).index).head(8); print(t.round(3).to_string())
    print('our features, the closest:'); print(s.reindex(s.abs().sort_values(ascending=False).index).head(6).round(3).to_string())
    # how much do the top 20 repeat each other?
    top=s.abs().nlargest(20).index; C=r[top].corr().abs().to_numpy(); print('top 20: average correlation between themselves',round(C[np.triu_indices(20,1)].mean(),2))
    res={}
    sets={**{f'top {n} by correlation':n for n in (1,5,10,20,50,100)},'all the features':None,'top 10 original columns':'raw'}
    for label,n in sets.items():
        p=np.zeros(len(f))
        for tr,te in folds:
            a=np.intersect1d(tr,np.flatnonzero(k)); b=np.intersect1d(te,np.flatnonzero(k)); cols=list(X) if n is None else corr(X.iloc[a][R] if n=='raw' else X.iloc[a],y.iloc[a]).nlargest(10 if n=='raw' else n).index.tolist()     # chosen without the hidden customers
            for seed in (0,1): p[b]+=lgb.LGBMClassifier(n_estimators=250,learning_rate=.03,num_leaves=15,min_child_samples=60,subsample=.8,subsample_freq=1,colsample_bytree=.4 if len(cols)>20 else .8,reg_lambda=10,n_jobs=2,random_state=seed,verbose=-1).fit(X.iloc[a][cols],y.iloc[a]).predict_proba(X.iloc[b][cols])[:,1]
        res[label]=AP(y[own],p[own]); out.setdefault(label,np.zeros(len(f)))[own]=p[own]
    print(pd.Series(res).round(4).to_string())
print('\nALL customers'); print(pd.Series({l:AP(y,p) for l,p in out.items()}).round(4).to_string())
