# Feature lab on the v5 training table (March -> September rows, same hidden customers as v5).
# 1. drift: which features look different in September than in the older months
# 2. duplicates: features that repeat each other
# 3. noise: LightGBM gain with the real target vs a shuffled target, measured inside each fold (no hidden customer used)
# 4. honest test of feature selections. Prints names, counts and scores only
import time, numpy as np, pandas as pd, lightgbm as lgb, warnings; warnings.filterwarnings('ignore')
from sklearn.metrics import average_precision_score as AP, roc_auc_score
from sklearn.model_selection import StratifiedKFold
pd.set_option('display.width', 200, 'display.max_rows', 200)
t0 = time.time(); log = lambda s: print(f'[{time.time() - t0:5.0f}s] {s}', flush=True)
data = pd.read_pickle('tables/train_table.pkl'); meta = pd.read_pickle('tables/table_meta.pkl')
LAST, FIRST, BASE = meta['LAST'], meta['FIRST'], meta['BASE']
NAME = {1: 'mobile', 0: 'MAXBOX'}
risk = (data.at_risk == 1).to_numpy(); sept = (data.M == LAST).to_numpy()
log(f'table {data.shape}, at risk {risk.sum():,}')

# ---------- 1. drift
DRIFT = {}
rng = np.random.default_rng(0)
for m in (1, 0):
    cols = [c for c in BASE[m] if pd.api.types.is_numeric_dtype(data[c])]
    k = np.flatnonzero(risk & (data.is_mobile == m).to_numpy()); k = rng.choice(k, min(len(k), 250_000), replace=False)
    d = data.iloc[k]; is_sep = (d.M == LAST).to_numpy()
    out = {}
    for c in cols:
        v = d[c].to_numpy(dtype='float64'); v = np.where(np.isnan(v), np.nanmin(v) - 1 if np.isfinite(v).any() else 0, v)
        out[c] = abs(roc_auc_score(is_sep, v) - .5) * 2 if np.unique(v).size > 1 else 0
    DRIFT[m] = pd.Series(out).sort_values(ascending=False)
    print(f'\n{NAME[m]}: features that separate September from March-August (0 = same, 1 = completely different)')
    print(DRIFT[m].head(25).round(3).to_string())
    # one model trying to tell September from the older months
    X = d[cols].astype('float32'); a = np.zeros(len(d))
    for tr, te in StratifiedKFold(3, shuffle=True, random_state=0).split(X, is_sep):
        mdl = lgb.LGBMClassifier(n_estimators=200, learning_rate=.08, num_leaves=31, colsample_bytree=.5, n_jobs=8, verbose=-1).fit(X.iloc[tr], is_sep[tr])
        a[te] = mdl.predict_proba(X.iloc[te])[:, 1]
    gain = pd.Series(mdl.booster_.feature_importance('gain'), index=cols)
    print(f'model September vs older months: AUC {roc_auc_score(is_sep, a):.3f} | it relies on:', ', '.join(gain.nlargest(10).index))
log('drift done')

# ---------- 2. duplicates
for m in (1, 0):
    cols = [c for c in BASE[m] if pd.api.types.is_numeric_dtype(data[c])]
    k = np.flatnonzero(risk & sept & (data.is_mobile == m).to_numpy()); k = rng.choice(k, min(len(k), 40_000), replace=False)
    r = data.iloc[k][cols].rank().corr().abs().to_numpy(); np.fill_diagonal(r, 0)
    iu = np.triu_indices(len(cols), 1); hi = r[iu] > .98
    pairs = sorted(zip(r[iu][hi], np.array(cols)[iu[0][hi]], np.array(cols)[iu[1][hi]]), reverse=True)
    print(f'\n{NAME[m]}: {len(pairs)} pairs of features with |Spearman| > 0.98, {len({b for _, _, b in pairs})} features could go. Examples:')
    for v, a_, b_ in pairs[:12]: print(f'  {v:.3f}  {a_}  ~  {b_}')
log('duplicates done')

# ---------- 3 + 4. noise and honest test
final_rows = data.loc[sept, ['target', 'is_mobile']]
strata = final_rows.is_mobile.astype(int).astype(str) + '_' + final_rows.target.astype(int).astype(str)
folds = [hidden for _, hidden in StratifiedKFold(3, shuffle=True, random_state=0).split(final_rows, strata)]     # same hidden customers as v1...v6
y = final_rows.target.astype(int).to_numpy(); mob = (final_rows.is_mobile == 1).to_numpy()
PARAMS = dict(n_estimators=300, learning_rate=.05, num_leaves=31, min_child_samples=100, subsample=.8, subsample_freq=1, colsample_bytree=.4, reg_lambda=10, n_jobs=8, verbose=-1)
CONF = ['all features', 'drop noise', 'top 150 by gain', 'top 100 by gain', 'top 60 by gain', 'drop 15 most drifting', 'drop 40 most drifting', 'drop duplicates + noise']
P = {c: pd.Series(0.0, index=final_rows.index) for c in CONF}
REPORT = []
for fi, position in enumerate(folds):
    hidden = final_rows.index[position]; learn = ~data.index.isin(hidden)
    for m in (1, 0):
        L = learn & risk & (data.is_mobile == m).to_numpy() & (data.M >= FIRST).to_numpy()
        H = sept & data.index.isin(hidden) & risk & (data.is_mobile == m).to_numpy()
        cols = [c for c in BASE[m] if data.loc[L, c].nunique() > 1]
        XL, yL, XH = data.loc[L, cols], data.target[L].astype(int), data.loc[H, cols]
        real = lgb.LGBMClassifier(**PARAMS, random_state=0).fit(XL, yL)
        P['all features'][XH.index] = real.predict_proba(XH)[:, 1]
        g_real = pd.Series(real.booster_.feature_importance('gain'), index=cols)
        nulls = []
        for s in (1, 2):                                                  # shuffle the answers inside each month: keeps the churn rate of each month
            ys = yL.groupby(data.M[L].to_numpy()).transform(lambda v: v.sample(frac=1, random_state=s).to_numpy())
            nulls.append(pd.Series(lgb.LGBMClassifier(**PARAMS, random_state=s).fit(XL, ys).booster_.feature_importance('gain'), index=cols))
        g_null = pd.concat(nulls, axis=1).max(axis=1)
        keep = g_real[g_real > g_null].index.tolist(); order = g_real.sort_values(ascending=False).index.tolist()
        num = [c for c in cols if pd.api.types.is_numeric_dtype(data[c])]
        r = data.loc[L & sept, num].sample(min(30_000, int((L & sept).sum())), random_state=0).rank().corr().abs()
        dup = set()
        for i, a_ in enumerate(num):                                      # of two near-copies, drop the one with less real gain
            for b_ in num[i + 1:]:
                if r.loc[a_, b_] > .98: dup.add(min((a_, b_), key=lambda c: g_real[c]))
        sets = {'drop noise': keep, 'top 150 by gain': order[:150], 'top 100 by gain': order[:100], 'top 60 by gain': order[:60],
                'drop 15 most drifting': [c for c in cols if c not in DRIFT[m].index[:15]], 'drop 40 most drifting': [c for c in cols if c not in DRIFT[m].index[:40]],
                'drop duplicates + noise': [c for c in keep if c not in dup]}
        for name, cs in sets.items():
            P[name][XH.index] = lgb.LGBMClassifier(**PARAMS, random_state=0).fit(XL[cs], yL).predict_proba(XH[cs])[:, 1]
        REPORT.append(pd.DataFrame({'fold': fi, 'product': NAME[m], 'real': g_real, 'null': g_null}))
        log(f'fold {fi} {NAME[m]}: {len(cols)} features, {len(keep)} beat the shuffled answers, {len(dup)} near-copies')

rep = pd.concat(REPORT); rep['beats_null'] = rep.real > rep.null
for m in (1, 0):
    t = rep[rep['product'] == NAME[m]].groupby(level=0).agg(real=('real', 'mean'), null=('null', 'mean'), folds_beating=('beats_null', 'sum'))
    t['share'] = t.real / t.real.sum()
    print(f'\n{NAME[m]}: features that never beat the shuffled answers (0 of 3 folds): {int((t.folds_beating == 0).sum())} of {len(t)}')
    print('  e.g.', ', '.join(t[t.folds_beating == 0].sort_values('real').index[:25]))
    print(f'{NAME[m]}: top 20 by real gain (% of total)'); print((t.share.nlargest(20) * 100).round(2).to_string())
pd.to_pickle({'gain': rep, 'drift': DRIFT}, 'tables/feature_report.pkl')

tab = pd.DataFrame({c: {'all': AP(y, p.to_numpy()), 'mobile': AP(y[mob], p.to_numpy()[mob]), 'MAXBOX': AP(y[~mob], p.to_numpy()[~mob])} for c, p in P.items()}).T
tab['gain'] = tab['all'] - tab.loc['all features', 'all']; print('\n', tab.round(4).to_string())
rng = np.random.default_rng(0); draws = [rng.integers(0, len(y), len(y)) for _ in range(300)]
pb = P['all features'].to_numpy(); bb = np.array([AP(y[d], pb[d]) for d in draws])
print('\nchange vs all features over 300 draws: mean, 90 % range, share of draws where it is better')
for c in CONF[1:]:
    p = P[c].to_numpy(); g = np.array([AP(y[d], p[d]) for d in draws]) - bb
    print(f'  {c:26s} {g.mean():+.4f}  [{np.quantile(g, .05):+.4f}, {np.quantile(g, .95):+.4f}]  better in {(g > 0).mean():.0%}')
log('done')
