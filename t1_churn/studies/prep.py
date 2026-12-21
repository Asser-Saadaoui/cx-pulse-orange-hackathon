# September features + candidate ideas, saved on the workspace for the study. Prints counts only
import re, matplotlib; matplotlib.use('Agg'); import numpy as np, pandas as pd
t=open('T1_v5.py').read(); g={}
for c in [b.partition('\n')[2] for b in re.split(r'^# %%',t,flags=re.M)[1:] if 'markdown' not in b.partition('\n')[0]]:
    if 'for M in TRAIN_MONTHS' in c: break
    exec(c,g)
h,W=g['hist'],g['WIDE']; f=g['features'](202609); f['target']=W['churn'][202610].reindex(f.index); f=f[f.target.notna()].copy()
months=list(range(202601,202610)); get=lambda c: W[c].reindex(index=f.index,columns=months).to_numpy()
act=np.where((f.is_mobile==1).to_numpy()[:,None], get('flag_30')==1, get('status')==0); seen=np.isfinite(get('churn'))
def since(x):                      # months since the last True, 99 = never since January
    r=x[:,::-1]; return np.where(r.any(1), r.argmax(1), 99)
f['new_since_topup']=since(get('total_recharge')>0); f['new_since_data']=since(get('total_usage_data')>0); f['new_since_out']=since(get('usage_voix')>0)
spring=(act[:,:5]&seen[:,:5]).sum(1); f['new_spring_active']=spring; f['new_summer_active']=act[:,5:8].sum(1)
start=(9-f.life_time).clip(-99); f['new_start_month']=np.where(start<1,0,start)      # 0 = before 2026
f['new_summer_line']=np.select([(start>=6),(spring==0)&(act[:,5:8].sum(1)>0),(spring>=4)],['started June or later','older line, silent until summer','active since spring'],'other')
h9=h[h.month<=202609]; ids=h9.msisdn.astype(str)
f['new_sites']=h9.groupby(ids.to_numpy()).site_code.nunique().reindex(f.index).to_numpy(); f['new_govs']=h9.groupby(ids.to_numpy()).gov.nunique().reindex(f.index).to_numpy()
z=lambda c: (f[c]>0).to_numpy()
f['new_use']=pd.Series(np.where(z('total_usage_data'),'data ','')+pd.Series(np.where(z('usage_voix'),'out ',''))+pd.Series(np.where(z('total_in'),'in ',''))+pd.Series(np.where(z('total_recharge'),'topup',''))).replace('','nothing').to_numpy()
rec=g['complaints']; rec=rec[(rec.creation_date<'2026-10-01')&(rec.creation_date>='2026-08-01')].sort_values('creation_date').drop_duplicates('msisdn',keep='last').set_index('msisdn')
f['new_reason']=rec.reason.astype(str).reindex(f.index).fillna('no contact').to_numpy(); f['new_rec_days']=(pd.Timestamp('2026-10-01')-rec.creation_date).dt.days.reindex(f.index).to_numpy()
f.to_pickle('tables/study.pkl'); print('ready', f.shape, 'churners', int(f.target.sum()))
