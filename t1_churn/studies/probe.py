# raw data only, up to September: every column x every month. Prints scores and column names only
import numpy as np, pandas as pd, lightgbm as lgb, warnings; warnings.filterwarnings('ignore')
from sklearn.metrics import average_precision_score as AP, roc_auc_score as AUC
from sklearn.model_selection import StratifiedKFold, cross_val_predict
h=pd.read_pickle('tables/bss_2026.pkl').drop_duplicates(['msisdn','month']); h['id']=h.msisdn.cat.codes
oof=pd.read_pickle('tables/t1_v5_oof.pkl'); ours=oof[['lgbm','xgboost','catboost + identities']].mean(axis=1)
cats=[c for c in h if str(h[c].dtype)=='category' and c!='msisdn']; 
for c in cats: h[c]=h[c].cat.codes.replace(-1,np.nan).astype('float32')
cols=[c for c in h if c not in('msisdn','month','id','is_mobile')]; print(len(cols),'raw columns')
names=pd.Series(h.msisdn.cat.categories.astype(str)); W={c:h.pivot(index='id',columns='month',values=c).astype('float32') for c in cols}; mob=h.drop_duplicates('id').set_index('id').is_mobile
# 1. oddities in the raw data, Sept -> Oct
y10=W['churn'][202610]; base=W['churn'][202609].notna()&y10.notna()
lt=W['life_time']; step=lt[202609]-lt[202608]
on=np.where(mob.reindex(lt.index)==1,W['flag_30'][202609]==1,True); 
for m in (1,0):
    k=base&(mob.reindex(base.index)==m)&on; print('\nproduct',m,'n',int(k.sum()),'churn',round(y10[k].mean()*100,2),'%')
    s=pd.DataFrame({'step':step[k].fillna(-99).clip(-5,5),'y':y10[k]}).groupby('step').y.agg(['size','mean']); print('tenure change Aug->Sep:'); print(s[s['size']>=200].round(3).to_string())
    miss=[]
    for c in cols:
        a=W[c][202609][k].isna()
        if 200<a.sum()<len(a)-200: miss.append((c,int(a.sum()),round(y10[k][a].mean()*100,1),round(y10[k][~a].mean()*100,1)))
    print('empty in September -> churn % when empty / when filled:'); print(pd.DataFrame(miss,columns=['column','n empty','empty %','filled %']).to_string(index=False))
# 2. model on the raw table, window of 6 months, every column
def table(M,win=6):
    d=pd.concat([W[c].reindex(columns=[M-j for j in range(win)]).set_axis([f'{c}_{j}' for j in range(win)],axis=1) for c in cols],axis=1); d['y']=W['churn'][M+1]; d['M']=M; d['mob']=mob.reindex(d.index); 
    risk=np.where(d.mob==1,d.flag_30_0==1,~((W['contract_status'].get(M)!=0)&(W['contract_status'].get(M-1)!=0)))
    return d[risk&d.churn_0.notna()]
T=pd.concat([table(M) for M in (202605,202606,202607,202608,202609)]); test=T[(T.M==202609)&T.y.isna()]; T=T[T.y.notna()]
X=[c for c in T if c not in('y','M','mob')]; last=T[T.M==202609]; res=pd.Series(0.,index=ours.index); pos=names.reindex
order=pd.Series(np.arange(len(names)),index=names.values); full=pd.Series(order.reindex(ours.index).to_numpy(),index=ours.index); target=y10.reindex(full.to_numpy()).to_numpy(); ismob=(mob.reindex(full.to_numpy())==1).to_numpy()
strata=pd.Series(ismob).astype(int).astype(str)+'_'+pd.Series(target).astype(int).astype(str)
for tr,te in StratifiedKFold(3,shuffle=True,random_state=0).split(full,strata):
    hid=full.to_numpy()[te]
    for m in (1,0):
        a=T[(T.mob==m)&~T.index.isin(hid)]; b=last[(last.mob==m)&last.index.isin(hid)]; u=[c for c in X if a[c].nunique()>1]
        g=lgb.LGBMClassifier(n_estimators=500,learning_rate=.03,num_leaves=31,min_child_samples=100,subsample=.8,subsample_freq=1,colsample_bytree=.3,reg_lambda=10,verbose=-1).fit(a[u],a.y)
        res.loc[names.iloc[b.index].to_numpy()]=g.predict_proba(b[u])[:,1]
        if te[0]<3: print('\ntop raw columns, product',m,pd.Series(g.booster_.feature_importance('gain'),index=u).nlargest(15).index.tolist())
def show(t,p): print(f'{t:28s} all {AP(target,p):.4f}  mobile {AP(target[ismob],p[ismob]):.4f}  MAXBOX {AP(target[~ismob],p[~ismob]):.4f}')
print(); show('ours',ours.to_numpy()); show('raw table',res.to_numpy()); show('mix',(ours+res).to_numpy()/2); res.to_pickle('tables/raw_oof.pkl')
# 3. are train and test customers really alike in September?
for m in (1,0):
    a=last[last.mob==m]; b=test[test.mob==m]; D=pd.concat([a,b]); z=np.r_[np.zeros(len(a)),np.ones(len(b))]; u=[c for c in X if D[c].nunique()>1]
    p=cross_val_predict(lgb.LGBMClassifier(n_estimators=100,verbose=-1),D[u],z,cv=3,method='predict_proba')[:,1]; print('train vs test, product',m,'AUC',round(AUC(z,p),3),'(0.5 = identical)')
