# no training of trees: saved predictions + a formula. Prints scores only
import os
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[v]='1'
import numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from sklearn.metrics import average_precision_score as AP
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
f=pd.read_pickle('tables/study.pkl'); o=pd.read_pickle('tables/t1_v5_oof.pkl'); f=f.loc[o.index]; y=f.target.astype(int).to_numpy(); mob=(f.is_mobile==1).to_numpy(); risk=(f.at_risk==1).to_numpy()
p=np.where(mob,o[['catboost, September x4','lgbm','xgboost']].mean(axis=1),o[['catboost + identities','lgbm']].mean(axis=1))
folds=list(StratifiedKFold(3,shuffle=True,random_state=0).split(f,pd.Series(mob).astype(int).astype(str)+'_'+pd.Series(y).astype(str)))
print('at risk', risk.sum(), '| trees v5: all %.4f mobile %.4f MAXBOX %.4f'%(AP(y,p),AP(y[mob],p[mob]),AP(y[~mob],p[~mob])))
print('\n1. EQUATION, mobile at risk')
k=mob&risk; i=np.flatnonzero(k); n=lambda c: f[c].fillna(0).clip(lower=0).to_numpy()[i]
have=[c for c in ('incoming_contacts','total_contacts','outgoing_contacts','incoming_messages','total_in','usage_voix') if c in f]
eq={}
for c in have:
    parts=[n(c)]+[n(f'{c}_m{j}') for j in (1,2) if f'{c}_m{j}' in f]
    best=None
    for d in (0,.25,.5,.75,1):                      # weight of older months
        S=sum(d**j*x for j,x in enumerate(parts)); Tm=sum(d**j for j in range(len(parts)))
        for r in (.1,.5,2):
            for b in (.02,.1,.5):
                q=((b+Tm)/(b+Tm+1)); s=(r+S)*np.log(q); a=AP(y[i],s)
                if best is None or a>best[0]: best=(a,d,r,b,s)
    eq[c]=best[4]; print(f'  P(zero) from {c:20s} AP {best[0]:.4f}  older-month weight {best[1]}')
E=pd.DataFrame(eq); E=pd.concat([E,np.log1p(-E).add_suffix('_log')],axis=1)
for c in ('new_summer_active','new_spring_active','life_time','total_recharge'): E[c]=np.log1p(n(c))
E['s']=(f.contract_status.astype(str).to_numpy()[i]=='s').astype(int)
pos=pd.Series(np.arange(len(i)),index=i); e=np.zeros(len(f))
for tr,te in folds:
    a=pos.reindex(tr).dropna().astype(int).to_numpy(); b=pos.reindex(te).dropna().astype(int).to_numpy()
    e[i[b]]=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=2000)).fit(E.iloc[a],y[i[a]]).predict_proba(E.iloc[b])[:,1]
print(f'  all the formulas in one equation: {AP(y[mob],e[mob]):.4f} | trees {AP(y[mob],p[mob]):.4f}')
for w in (.1,.2,.3): print(f'  trees + {w:.0%} equation: {AP(y[mob],((1-w)*p+w*e)[mob]):.4f}')
print('\n2. BALANCE between products: MAXBOX scores multiplied by')
for m in (.25,.5,.7,.85,1,1.2,1.5,2,4): print(f'  x{m}: {AP(y,np.where(mob,p,p*m)):.4f}')
print('\n3. WHAT 0.65 NEEDS'); L=np.log(np.clip(p,1e-9,1-1e-9)/(1-np.clip(p,1e-9,1-1e-9)))
for t,m in (('mobile only improves',mob),('MAXBOX only improves',~mob),('both improve',mob|True)):
    lo,hi=0,30
    for _ in range(30):
        c=(lo+hi)/2; s=L+c*y*m
        lo,hi=(c,hi) if AP(y,s)<.65 else (lo,c)
    s=L+hi*y*m; print(f'  {t}: all {AP(y,s):.3f} with mobile {AP(y[mob],s[mob]):.3f}, MAXBOX {AP(y[~mob],s[~mob]):.3f}')
g=np.random.default_rng(0); size=int(.3*47750); B=[]
for _ in range(400): j=g.choice(len(y),size,replace=False); B.append(AP(y[j],p[j]))
print(f'\npublic-size samples ({size:,} customers): average {np.mean(B):.4f}, spread (1 sd) {np.std(B):.4f}, middle 95 %: {np.percentile(B,2.5):.3f}-{np.percentile(B,97.5):.3f}, highest of 400: {max(B):.3f}')
