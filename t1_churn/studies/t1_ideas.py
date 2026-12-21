# Four ideas from the EDA, tested on top of the v5 features (Sept -> Oct, same hidden customers). Prints counts and scores only
import os, time, numpy as np, pandas as pd, lightgbm as lgb, boto3, warnings; warnings.filterwarnings('ignore')
from sklearn.metrics import average_precision_score as AP
from sklearn.model_selection import StratifiedKFold
t0 = time.time()
f = pd.read_pickle('tables/study.pkl'); y = f.target.astype(int)
h = pd.read_pickle('tables/bss_2026.pkl').drop_duplicates(['msisdn', 'month'])
h = h[h.month.between(202601, 202609)]; h['id'] = h.msisdn.astype(str); h = h[h.id.isin(f.index)]
taken = [c for c in h if c.startswith('montant_achat_sos')]; repaid = [c for c in h if c.startswith('montant_remb_sos')]
h['sos_net'] = h[taken].sum(axis=1) - h[repaid].sum(axis=1); h['sos_taken'] = h[taken].sum(axis=1)
h['act'] = np.where(h.is_mobile == 1, h.flag_30 == 1, h.contract_status.astype(str).str.lower().str[:1] == 'a').astype(float)
M = list(range(202601, 202610))
W = {c: h.pivot(index='id', columns='month', values=c).reindex(index=f.index, columns=M).to_numpy(dtype='float64')
     for c in ['total_bonus', 'total_forfait', 'total_option', 'total_usage_data', 'total_contacts', 'incoming_contacts', 'act', 'sos_net', 'sos_taken']}
L = {c: np.log1p(np.clip(np.nan_to_num(v), 0, None)) for c, v in W.items()}
sep, aug, jul, jun = 8, 7, 6, 5                                   # column positions
recent = lambda c: L[c][:, [aug, sep]].mean(1); before = lambda c: L[c][:, 3:6].mean(1)     # Aug-Sep vs Apr-Jun
x = pd.DataFrame(index=f.index)

# A. lines kept for bonuses
paid = np.nan_to_num(W['total_forfait']) + np.nan_to_num(W['total_option']); bon = np.nan_to_num(W['total_bonus'])
share = np.where(paid + bon > 0, bon / np.maximum(paid + bon, 1e-9), np.nan)
A = {'A_bonus_share': share[:, sep], 'A_bonus_share_jja': np.nanmean(share[:, jun:sep], 1), 'A_bonus_jump': recent('total_bonus') - before('total_bonus'),
     'A_data_jump': recent('total_usage_data') - before('total_usage_data'), 'A_contacts_drop': recent('total_contacts') - before('total_contacts')}
act = np.nan_to_num(W['act'])
off = act[:, ::-1] == 0; A['A_months_since_off'] = np.where(off.any(1), off.argmax(1), 99)                 # 0 = off in September
A['A_back_recent'] = ((act[:, sep] == 1) & ((act[:, jul] == 0) | (act[:, aug] == 0))).astype(float)
A['A_back_with_bonus'] = A['A_back_recent'] * (A['A_bonus_jump'] > .5)
A['A_active_apr_sep'] = act[:, 3:9].sum(1)

# B. data without contacts
con = np.nan_to_num(W['total_contacts']); dat = np.nan_to_num(W['total_usage_data'])
B = {'B_data_per_contact': L['total_usage_data'][:, sep] - L['total_contacts'][:, sep],
     'B_data_per_contact_3m': (L['total_usage_data'][:, jul:] - L['total_contacts'][:, jul:]).mean(1),
     'B_data_no_contacts': ((dat[:, sep] > 0) & (con[:, sep] <= 2)).astype(float),
     'B_data_no_contacts_3m': ((dat[:, jul:] > 0) & (con[:, jul:] <= 2)).sum(1),
     'B_in_share': np.where(con[:, sep] > 0, np.nan_to_num(W['incoming_contacts'][:, sep]) / np.maximum(con[:, sep], 1), np.nan)}

# C. emergency credit debt growing
net = np.nan_to_num(W['sos_net']); tk = np.nan_to_num(W['sos_taken'])
C = {'C_debt_jas': net[:, jul:].sum(1), 'C_debt_amj': net[:, 3:6].sum(1), 'C_debt_growth': net[:, jul:].sum(1) - net[:, 3:6].sum(1),
     'C_debt_since_jan': net.sum(1), 'C_sos_months_3m': (tk[:, jul:] > 0).sum(1), 'C_debt_sep_vs_jun': np.cumsum(net, 1)[:, sep] - np.cumsum(net, 1)[:, jun]}

# D. cancellation complaints
s3 = boto3.client('s3', region_name='eu-north-1')
rec = pd.concat([pd.read_csv(s3.get_object(Bucket='YOUR-BUCKET', Key=f'Data/lot_teams/reclamations/reclamations_{p}_2026.csv', ExpectedBucketOwner='630013976956')['Body'],
                             usecols=['msisdn', 'creation_date', 'typologie'], dtype={'msisdn': str}) for p in ('mobile', 'maxbox')])
rec['d'] = pd.to_datetime(rec.creation_date, errors='coerce', format='mixed'); rec = rec[rec.d.notna() & (rec.d < '2026-10-01') & rec.msisdn.isin(f.index)]
rec['fam'] = rec.typologie.astype('string').str.strip().str.upper().str[:3]
res = rec[rec.fam == 'RES']; q3 = rec.d >= '2026-07-01'; days = lambda s: (pd.Timestamp('2026-10-01') - s).dt.days
last = rec.sort_values('d').drop_duplicates('msisdn', keep='last').set_index('msisdn')
D = {'D_res_jas': res[res.d >= '2026-07-01'].groupby('msisdn').size().reindex(f.index).fillna(0).to_numpy(),
     'D_res_ever': res.groupby('msisdn').size().reindex(f.index).fillna(0).to_numpy(),
     'D_res_days': days(res.groupby('msisdn').d.max()).reindex(f.index).to_numpy(),
     'D_last_is_res': (last.fam.reindex(f.index) == 'RES').astype(float).to_numpy(),
     'D_last_days': days(last.d).reindex(f.index).to_numpy(),
     'D_complaints_jas': rec[q3].groupby('msisdn').size().reindex(f.index).fillna(0).to_numpy()}
IDEAS = {'A bonus lines': A, 'B data without contacts': B, 'C SOS debt growth': C, 'D cancellation complaints': D}
for d in IDEAS.values():
    for k, v in d.items(): x[k] = np.asarray(v, dtype='float32')
print(f'features built in {time.time() - t0:.0f} s')

# how many customers, churn rate (customers at risk, groups of 50+)
for m, name in ((1, 'mobile'), (0, 'MAXBOX')):
    k = (f.is_mobile == m) & (f.at_risk == 1); yy = y[k]; print(f'\n{name}: {int(k.sum()):,} at risk, churn {yy.mean():.2%}')
    for col, cond in {'A_back_recent': x.A_back_recent == 1, 'A_back_with_bonus': x.A_back_with_bonus == 1, 'B_data_no_contacts': x.B_data_no_contacts == 1,
                      'C_debt_growth > 0': x.C_debt_growth > 0, 'D_res_jas > 0': x.D_res_jas > 0, 'D_last_is_res': x.D_last_is_res == 1}.items():
        c = cond[k]
        print(f'  {col:20s} yes {int(c.sum()):7,}  churn {yy[c].mean():6.2%}' if c.sum() >= 50 else f'  {col:20s} fewer than 50 customers')

# models: v5 features vs v5 features + each idea
ban = ['target', 'is_mobile', 'at_risk', 'M'] + [c for c in f if c.startswith(('id_', 'new_'))]
X = f.drop(columns=[c for c in ban if c in f]).copy()
for c in X.select_dtypes(exclude='number'): X[c] = X[c].astype('category').cat.codes.replace(-1, np.nan)
X = pd.concat([X.astype('float32'), x], axis=1).replace([np.inf, -np.inf], np.nan)
base = [c for c in X if c not in x]
CONF = {'v5 features': base, **{f'+ {n}': base + list(d) for n, d in IDEAS.items()}, '+ all four': base + list(x)}
strat = f.is_mobile.astype(int).astype(str) + '_' + y.astype(str)
splits = [list(StratifiedKFold(3, shuffle=True, random_state=s).split(f, strat)) for s in (0, 1)]
P = {c: np.zeros((2, len(f))) for c in CONF}
for m in (1, 0):
    k = ((f.is_mobile == m) & (f.at_risk == 1)).to_numpy()
    for label, cols in CONF.items():
        for s, folds in enumerate(splits):
            for tr, te in folds:
                a = np.intersect1d(tr, np.flatnonzero(k)); b = np.intersect1d(te, np.flatnonzero(k))
                for seed in (0, 1):
                    P[label][s, b] += lgb.LGBMClassifier(n_estimators=300, learning_rate=.03, num_leaves=15, min_child_samples=60, subsample=.8, subsample_freq=1,
                                                         colsample_bytree=.4, reg_lambda=10, n_jobs=8, random_state=seed, verbose=-1).fit(X.iloc[a][cols], y.iloc[a]).predict_proba(X.iloc[b][cols])[:, 1] / 2
        print(f'  {"mobile" if m else "MAXBOX"} {label} done ({time.time() - t0:.0f} s)', flush=True)

mob = (f.is_mobile == 1).to_numpy(); box = ~mob; yv = y.to_numpy()
rows = {}
for label in CONF:
    p = P[label].mean(0)
    rows[label] = {'all': AP(yv, p), 'mobile': AP(yv[mob], p[mob]), 'MAXBOX': AP(yv[box], p[box]),
                   'split 0': AP(yv, P[label][0]), 'split 1': AP(yv, P[label][1])}
t = pd.DataFrame(rows).T; t['gain'] = t['all'] - t.loc['v5 features', 'all']
print('\n', t.round(4).to_string())

# is the gain real? same 300 random draws of customers for every version
rng = np.random.default_rng(0); draws = [rng.integers(0, len(f), len(f)) for _ in range(300)]
pb = P['v5 features'].mean(0); bb = np.array([AP(yv[d], pb[d]) for d in draws])
print('\nchange vs v5 features over 300 draws: mean, 90 % range, share of draws where it is better')
for label in list(CONF)[1:]:
    p = P[label].mean(0); g = np.array([AP(yv[d], p[d]) for d in draws]) - bb
    print(f'  {label:30s} {g.mean():+.4f}  [{np.quantile(g, .05):+.4f}, {np.quantile(g, .95):+.4f}]  better in {(g > 0).mean():.0%}')
pd.to_pickle(x, 'tables/ideas_features.pkl')
print(f'\ndone in {time.time() - t0:.0f} s')
