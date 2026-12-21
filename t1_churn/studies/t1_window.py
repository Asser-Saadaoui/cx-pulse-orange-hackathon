# Fix the drift: features counted "since January" recomputed on a fixed 6-month window, and group churn rates
# divided by the product's average of the same month. Honest test on the same hidden customers. Prints names and scores only
import re, time, matplotlib; matplotlib.use('Agg')
import numpy as np, pandas as pd, lightgbm as lgb, warnings; warnings.filterwarnings('ignore')
from sklearn.metrics import average_precision_score as AP, roc_auc_score
from sklearn.model_selection import StratifiedKFold
t0 = time.time(); log = lambda s: print(f'[{time.time() - t0:5.0f}s] {s}', flush=True)

# ---------- the v5 code up to the features (data, WIDE, helpers), without building the table again
g = {}
for cell in [b.partition('\n')[2] for b in re.split(r'^# %%', open('T1_v5.py').read(), flags=re.M)[1:] if 'markdown' not in b.partition('\n')[0]]:
    if 'for M in TRAIN_MONTHS' in cell: break
    exec(cell, g)
hist, WIDE, SOS, ID, MONTH = g['hist'], g['WIDE'], g['SOS'], g['ID'], g['MONTH']
streak, others_rate = g['streak'], g['others_rate']
log('v5 code loaded')
data = pd.read_pickle('tables/train_table.pkl'); X_test = pd.read_pickle('tables/test_table.pkl'); meta = pd.read_pickle('tables/table_meta.pkl')
LAST, FIRST, BASE = meta['LAST'], meta['FIRST'], meta['BASE']

def windowed(M):
    """The 'since January' features of v3/v4, on the 6 months M-5 ... M only."""
    now = hist[hist[MONTH] == M].copy(); now.index = now[ID].astype(str)
    months = [M - k for k in range(6)]; first = M - 5
    A = {c: WIDE[c].reindex(index=now.index, columns=months).to_numpy() for c in ('churn', 'flag_30', 'status', 'bill')}
    seen = np.isfinite(A['churn']).sum(1); churned = A['churn'] == 1; new = {}
    new['v3_months_known'] = seen
    new['v3_churns_per_month'] = churned.sum(1) / np.maximum(seen, 1)
    new['v3_months_since_churn'] = np.where(churned.any(1), churned.argmax(1), np.nan)
    second = churned & (churned.cumsum(1) == 2)
    new['v3_between_churns'] = np.where(second.any(1), second.argmax(1) - churned.argmax(1), np.nan)
    new['v3_active_share'] = (A['flag_30'] == 1).sum(1) / np.maximum(seen, 1)
    new['v3_active_streak'] = streak(A['flag_30'] == 1); new['v3_status_streak'] = streak(A['status'] == 0); new['v3_bill_streak'] = streak(A['bill'] == 1)
    new['v3_comebacks'] = ((A['flag_30'][:, :-1] == 1) & (A['flag_30'][:, 1:] == 0)).sum(1)
    new['v3_sos_debt'] = np.nansum(SOS.reindex(index=now.index, columns=months).to_numpy(), 1)
    new['s_rate_all'], new['s_months_seen'] = others_rate(M, ['shop'], now, first)
    new['s_trend'] = others_rate(M, ['shop'], now, M)[0] / new['s_rate_all']
    new['s_offer_rate'] = others_rate(M, ['shop', 'offer'], now, first)[0]; new['s_gov_rate'] = others_rate(M, ['shop', 'gov'], now, first)[0]
    new['s_run_rate'] = others_rate(M, ['shop', 'run3'], now, first)[0]
    for name, keys in {'shop': ['shop', 'started'], 'offer': ['offer', 'started'], 'gov': ['gov', 'started']}.items():
        new[f'c_{name}_rate'], new[f'c_{name}_months'] = others_rate(M, keys, now, first, k=10)
    for name, keys in {'run': ['run'], 'since': ['since'], 'since_bill': ['since', 'bill0'], 'offer_run': ['offer', 'run3'], 'run_since': ['run', 'since']}.items():
        new[f'p_risk_{name}'] = others_rate(M, keys, now, first, 50)[0]
    O = np.where(now.is_mobile.to_numpy()[:, None] == 1, A['flag_30'] == 1, A['status'] == 0)
    current = streak(O); stops = (O[:, 1:] & ~O[:, :-1]).sum(1); starts = (~O[:, 1:] & O[:, :-1] & np.isfinite(A['churn'][:, 1:])).sum(1)
    usual = np.where(stops > 0, (O.sum(1) - current) / np.maximum(stops, 1), np.nan)
    new['p_stops'], new['p_starts'], new['p_usual_active'] = stops, starts, usual
    with np.errstate(all='ignore'):
        new['p_current_vs_usual'] = current / usual
        new['p_usual_pause'] = np.where(starts > 0, ((~O) & np.isfinite(A['churn'])).sum(1) / np.maximum(starts, 1), np.nan)
    return pd.DataFrame(new, index=now.index).astype('float32').replace([np.inf, -np.inf], np.nan)

def apply_window(table, month_of_rows):
    out = table.copy()
    for M in sorted(set(month_of_rows)):
        rows = np.asarray(month_of_rows) == M; w = windowed(M); cols = [c for c in w if c in out]
        out.loc[rows, cols] = w.reindex(out.index[rows])[cols].to_numpy()
        log(f'  window {M} done')
    return out

RATES = [c for c in data if c.startswith(('rate_', 'v3_rate_', 's_rate_', 'p_risk_')) or c in ('s_offer_rate', 's_gov_rate', 's_run_rate') or re.match(r'c_\w+_rate(_1m)?$', c)]
def relative(table, ref):
    """Each group rate divided by the average of the same product and month (customers at risk of the training table)."""
    out = table.copy(); r = ref[ref.at_risk == 1]
    for c in RATES:
        mean = r.groupby(['is_mobile', 'M'])[c].mean()
        key = pd.MultiIndex.from_arrays([out.is_mobile.to_numpy(), out.M.to_numpy() if 'M' in out else np.full(len(out), LAST)])
        out[c] = (out[c].to_numpy() / mean.reindex(key).to_numpy()).astype('float32')
    return out

data_w = apply_window(data, data.M.to_numpy())
X_test_w = apply_window(X_test, np.full(len(X_test), LAST))
VERSIONS = {'v5 features': data, 'rates relative to the month': relative(data, data), 'window 6 months + relative rates': relative(data_w, data_w)}
pd.to_pickle({'train': VERSIONS['window 6 months + relative rates'], 'test': relative(X_test_w, data_w), 'rates': RATES}, 'tables/train_table_window.pkl')
log(f'versions built, {len(RATES)} rate columns made relative')

# ---------- drift after the fix: can a model still tell September from the older months?
risk = (data.at_risk == 1).to_numpy(); rng = np.random.default_rng(0)
for m, name in ((1, 'mobile'), (0, 'MAXBOX')):
    k = np.flatnonzero(risk & (data.is_mobile == m).to_numpy()); k = rng.choice(k, min(len(k), 200_000), replace=False)
    is_sep = (data.M.to_numpy()[k] == LAST); cols = [c for c in BASE[m] if pd.api.types.is_numeric_dtype(data[c])]
    for label, d in VERSIONS.items():
        X = d.iloc[k][cols]; a = np.zeros(len(k))
        for tr, te in StratifiedKFold(3, shuffle=True, random_state=0).split(X, is_sep):
            a[te] = lgb.LGBMClassifier(n_estimators=150, learning_rate=.08, colsample_bytree=.5, n_jobs=8, verbose=-1).fit(X.iloc[tr], is_sep[tr]).predict_proba(X.iloc[te])[:, 1]
        one = pd.Series({c: abs(roc_auc_score(is_sep, np.nan_to_num(X[c].to_numpy(), nan=-9e9)) - .5) * 2 for c in cols})
        print(f'{name:6s} | {label:34s} | September vs older: model AUC {roc_auc_score(is_sep, a):.3f} | most drifting: ' + ', '.join(f'{c} {v:.2f}' for c, v in one.nlargest(4).items()))
log('drift done')

# ---------- honest test
sept = (data.M == LAST).to_numpy()
final_rows = data.loc[sept, ['target', 'is_mobile']]
strata = final_rows.is_mobile.astype(int).astype(str) + '_' + final_rows.target.astype(int).astype(str)
folds = [hidden for _, hidden in StratifiedKFold(3, shuffle=True, random_state=0).split(final_rows, strata)]
y = final_rows.target.astype(int).to_numpy(); mob = (final_rows.is_mobile == 1).to_numpy()
PARAMS = dict(n_estimators=300, learning_rate=.05, num_leaves=31, min_child_samples=100, subsample=.8, subsample_freq=1, colsample_bytree=.4, reg_lambda=10, n_jobs=8, verbose=-1)
CONF = {'v5 features': ('v5 features', FIRST), 'rates relative to the month': ('rates relative to the month', FIRST),
        'window 6 months + relative rates': ('window 6 months + relative rates', FIRST),
        'window + relative, trained Jun-Sep': ('window 6 months + relative rates', 202606), 'v5 features, trained Jun-Sep': ('v5 features', 202606)}
P = {c: pd.Series(0.0, index=final_rows.index) for c in CONF}
for position in folds:
    hidden = final_rows.index[position]; learn = ~data.index.isin(hidden)
    for m in (1, 0):
        H = sept & data.index.isin(hidden) & risk & (data.is_mobile == m).to_numpy()
        for label, (version, first) in CONF.items():
            d = VERSIONS[version]
            L = learn & risk & (data.is_mobile == m).to_numpy() & (data.M >= first).to_numpy()
            cols = [c for c in BASE[m] if d.loc[L, c].nunique() > 1]
            p = 0
            for seed in (0, 1): p = p + lgb.LGBMClassifier(**PARAMS, random_state=seed).fit(d.loc[L, cols], d.target[L].astype(int)).predict_proba(d.loc[H, cols])[:, 1] / 2
            P[label][d.index[H]] = p
    log(f'fold done')
tab = pd.DataFrame({c: {'all': AP(y, p.to_numpy()), 'mobile': AP(y[mob], p.to_numpy()[mob]), 'MAXBOX': AP(y[~mob], p.to_numpy()[~mob])} for c, p in P.items()}).T
tab['gain'] = tab['all'] - tab.loc['v5 features', 'all']; print('\n', tab.round(4).to_string())
draws = [np.random.default_rng(0).integers(0, len(y), len(y)) for _ in range(1)] + [np.random.default_rng(s).integers(0, len(y), len(y)) for s in range(1, 300)]
pb = P['v5 features'].to_numpy(); bb = np.array([AP(y[d], pb[d]) for d in draws])
print('\nchange vs v5 features over 300 draws: mean, 90 % range, share of draws where it is better (all | mobile | MAXBOX)')
for c in list(CONF)[1:]:
    p = P[c].to_numpy(); g_ = np.array([AP(y[d], p[d]) for d in draws]) - bb
    gm = np.array([AP(y[d][mob[d]], p[d][mob[d]]) - AP(y[d][mob[d]], pb[d][mob[d]]) for d in draws[:100]])
    gx = np.array([AP(y[d][~mob[d]], p[d][~mob[d]]) - AP(y[d][~mob[d]], pb[d][~mob[d]]) for d in draws[:100]])
    print(f'  {c:36s} {g_.mean():+.4f} [{np.quantile(g_, .05):+.4f}, {np.quantile(g_, .95):+.4f}] better {(g_ > 0).mean():.0%} | mobile better {(gm > 0).mean():.0%} | MAXBOX {gx.mean():+.4f} better {(gx > 0).mean():.0%}')
pd.to_pickle(P, 'tables/window_oof.pkl'); log('done')
