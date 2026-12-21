# same features must come out when every row after month M is deleted first. Prints column names only
import re,os,matplotlib; matplotlib.use('Agg'); import pandas as pd, time
t=open('T1_v4.py').read(); cells=[b.partition('\n')[2] for b in re.split(r'^# %%',t,flags=re.M)[1:] if 'markdown' not in b.partition('\n')[0]]
g={}; again=[]
for c in cells:
    if 'for M in TRAIN_MONTHS' in c: break
    if 'def wide(' in c or '"was_at_risk"] = previous' in c or 'hist["started"]' in c: again.append(c)
    if 'def wide(' in c: base=g['hist'].copy()
    exec(c,g)
M=202608; s=time.time(); a=g['features'](M); print('seconds per month',round(time.time()-s),'| features',a.shape[1])
g['hist']=base[base.month<=M].copy(); g['complaints']=g['complaints'][g['complaints'].creation_date<'2026-09-01'].copy(); g['incidents']=g['incidents'][g['incidents'].date_debut<'2026-09-01']
for c in again: exec(c,g)
b=g['features'](M); f=lambda d,c:d[c].astype(object).where(d[c].notna(),'~').astype(str).to_numpy()
print('changed when the future is removed:',[c for c in a if not (f(a,c)==f(b,c)).all()])
