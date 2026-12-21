# T1 v7: v5 features + rates relative to the month - noise features (+ network features for mobile if they win),
# tuned LightGBM + tuned XGBoost + CatBoost, soft vote per product, compared with v6 on the same hidden customers.
# Writes ~/submission_t1_v7.csv. Prints scores and counts only
import json, time, numpy as np, pandas as pd, lightgbm as lgb, xgboost as xgb, warnings; warnings.filterwarnings('ignore')
from catboost import CatBoostClassifier
from pathlib import Path
from t1_common import load, folds, masks, as_codes, AP, HERE, NAME
t0 = time.time(); log = lambda s: print(f'[{time.time() - t0:5.0f}s] {s}', flush=True)
data, test, meta, COLS = load(); LAST, FIRST = meta['LAST'], meta['FIRST']
final_rows, FOLDS = folds(data, LAST)
y = final_rows.target.astype(int).to_numpy(); mob = (final_rows.is_mobile == 1).to_numpy()

# ---------- network features (mobile candidates): train rows from t1_network.py, test customers at September
NET_TRAIN = pd.read_pickle(HERE / 'tables/net_features.pkl')
assert len(NET_TRAIN) == len(data) and (NET_TRAIN.index == data.index).all()
net = pd.read_pickle(HERE / 'tables/net_site_month.pkl'); inv = pd.read_pickle(HERE / 'tables/net_site_inventory.pkl')
h = pd.read_pickle(HERE / 'tables/bss_2026.pkl')[['msisdn', 'month', 'site']]
h = h[h.month == LAST].drop_duplicates('msisdn'); site = pd.Series(h.site.astype(str).str[:8].to_numpy(), index=h.msisdn.astype(str).to_numpy()).reindex(test.index).to_numpy()
NOW = [c[2:] for c in NET_TRAIN if c.startswith('n_') and not c.endswith('_change')]; CHANGE = [c[2:-7] for c in NET_TRAIN if c.endswith('_change')]
at = lambda k: net.reindex(pd.MultiIndex.from_arrays([site, np.full(len(site), LAST - k)]))
cur = at(0); before = np.nanmean(np.stack([at(k)[CHANGE].to_numpy() for k in (1, 2, 3)]), axis=0)
NET_TEST = pd.DataFrame({f'n_{c}': cur[c].to_numpy() for c in NOW}, index=test.index)
for i, c in enumerate(CHANGE): NET_TEST[f'n_{c}_change'] = cur[c].to_numpy() - before[:, i]
NET_TEST = pd.concat([NET_TEST, inv.reindex(site).set_axis(test.index)], axis=1)[list(NET_TRAIN)].astype('float32').replace([np.inf, -np.inf], np.nan)
NETC = list(NET_TRAIN)
data = pd.concat([data, NET_TRAIN], axis=1); test = pd.concat([test, NET_TEST], axis=1)
log(f'network features: test customers with a home site {pd.notna(site).mean():.1%}')

# ---------- models
BEST = {p: json.load(open(HERE / f'tables/best_{p}.json')) for p in ('mobile', 'MAXBOX')}
for p in BEST: print(p, {k: (round(v['score'], 4), 'v5 settings', None if v['v5_settings'] is None else round(v['v5_settings'], 4), v['complete'], 'trials') for k, v in BEST[p].items()})
def tuned(kind, m):
    b = BEST[NAME[m]].get(kind)
    use = b is not None and b['v5_settings'] is not None and b['score'] > b['v5_settings'] + .001                 # tuned settings only if clearly better
    return b['params'] if use else None
CAT_TEXT = lambda X: X.assign(**{c: X[c].astype(object).where(X[c].notna(), 'empty').astype(str) for c in X.select_dtypes('category').columns})
def make(kind, m, seed):
    if kind == 'lgbm':
        p = tuned('lgbm', m) or dict(n_estimators=500, learning_rate=.03, num_leaves=31, min_child_samples=100, colsample_bytree=.4, subsample=.8, reg_lambda=10)
        return lgb.LGBMClassifier(**p, subsample_freq=1, n_jobs=8, verbose=-1, random_state=seed)
    if kind == 'xgboost':
        p = tuned('xgboost', m) or dict(n_estimators=400, learning_rate=.04, max_depth=6, min_child_weight=5, colsample_bytree=.4, subsample=.8, reg_lambda=10)
        return xgb.XGBClassifier(**p, tree_method='hist', n_jobs=8, random_state=seed)
    return CatBoostClassifier(iterations=500, learning_rate=.06, depth=6, l2_leaf_reg=8, rsm=.4, border_count=64, random_seed=seed, verbose=0, allow_writing_files=False, thread_count=8)
def fit_predict(kind, m, cols, L, Xnew, seed=0):
    XL = data.loc[L, cols]
    if kind == 'xgboost': return make(kind, m, seed).fit(as_codes(XL), data.target[L].astype(int)).predict_proba(as_codes(Xnew[cols]))[:, 1]
    if kind == 'catboost':
        text = list(XL.select_dtypes('category').columns)
        return make(kind, m, seed).fit(CAT_TEXT(XL), data.target[L].astype(int), cat_features=text).predict_proba(CAT_TEXT(Xnew[cols]))[:, 1]
    return make(kind, m, seed).fit(XL, data.target[L].astype(int)).predict_proba(Xnew[cols])[:, 1]

MEMBERS = {'lgbm': 'lgbm', 'xgboost': 'xgboost', 'catboost': 'catboost', 'lgbm + network': 'lgbm'}
OOF = pd.DataFrame(0.0, index=final_rows.index, columns=list(MEMBERS))
for i, hidden in enumerate(FOLDS):
    for m in (1, 0):
        L, H = masks(data, hidden, m, FIRST, LAST)
        for name, kind in MEMBERS.items():
            if name == 'lgbm + network' and m == 0: continue
            cols = COLS[m] + (NETC if name.endswith('network') else [])
            OOF.loc[data.index[H], name] = fit_predict(kind, m, cols, L, data.loc[H])
        log(f'fold {i} {NAME[m]} done')
OOF.to_pickle(HERE / 'tables/t1_v7_oof.pkl')
rep = lambda p: (AP(y, p), AP(y[mob], p[mob]), AP(y[~mob], p[~mob]))
print('\nsingle models (all | mobile | MAXBOX):'); [print(f'  {c:16s}', ' | '.join(f'{v:.4f}' for v in rep(OOF[c].to_numpy()))) for c in OOF]

# network for mobile? only if lgbm + network beats lgbm in 80 % of the draws
draws = [np.random.default_rng(s).integers(0, len(y), len(y)) for s in range(300)]
def better(a, b, k):
    g = np.array([AP(y[d][k[d]], a[d][k[d]]) - AP(y[d][k[d]], b[d][k[d]]) for d in draws[:150]]); return g.mean(), (g > 0).mean()
gm, share = better(OOF['lgbm + network'].to_numpy(), OOF['lgbm'].to_numpy(), mob)
USE_NET = share >= .8; print(f'\nmobile network features: {gm:+.4f}, better in {share:.0%} -> {"used" if USE_NET else "not used"}')

# soft vote per product: start from the best model, a model joins only if the average gains > 0.0005
CHOSEN = {}
for m in (1, 0):
    k = mob if m == 1 else ~mob
    names = [c for c in OOF if (c != 'lgbm + network' or (m == 1 and USE_NET)) and not (m == 1 and USE_NET and c == 'lgbm')]
    s = lambda group: AP(y[k], OOF.loc[k, group].mean(axis=1).to_numpy())
    chosen = [max(names, key=lambda c: s([c]))]
    for c in sorted(names, key=lambda c: -s([c])):
        if c not in chosen and s(chosen + [c]) > s(chosen) + .0005: chosen.append(c)
    CHOSEN[m] = chosen; print(f'{NAME[m]} vote: {chosen} -> {s(chosen):.4f}')
vote = pd.Series(0.0, index=final_rows.index)
for m in (1, 0):
    k = mob if m == 1 else ~mob; vote[k] = OOF.loc[k, CHOSEN[m]].mean(axis=1).to_numpy()
plain = pd.Series(0.0, index=final_rows.index)
for m in (1, 0):
    k = mob if m == 1 else ~mob; plain[k] = OOF.loc[k, ['lgbm', 'xgboost', 'catboost']].mean(axis=1).to_numpy()
v6 = pd.read_pickle(HERE / 'tables/t1_v6_oof.pkl').reindex(final_rows.index)
v6p = np.where(mob, v6[['lgbm', 'catboost', 'xgboost', 'extratrees']].mean(axis=1), v6[['lgbm', 'catboost', 'xgboost']].mean(axis=1))
print('\n                   all | mobile | MAXBOX')
for label, p in (('v6 (public 0.5622)', v6p), ('v7 vote of 3', plain.to_numpy()), ('v7 chosen vote', vote.to_numpy())): print(f'  {label:20s}', ' | '.join(f'{v:.4f}' for v in rep(p)))
bb = np.array([AP(y[d], v6p[d]) for d in draws]); g = np.array([AP(y[d], vote.to_numpy()[d]) for d in draws]) - bb
print(f'v7 - v6: {g.mean():+.4f} [{np.quantile(g, .05):+.4f}, {np.quantile(g, .95):+.4f}], v7 better in {(g > 0).mean():.0%} of 300 draws')

# ---------- final models on everybody, 2 seeds
score = np.zeros(len(test)); everyone = np.ones(len(data), bool)
for m in (1, 0):
    b = ((test.is_mobile == m) & (test.at_risk == 1)).to_numpy()
    L = everyone & (data.at_risk == 1).to_numpy() & (data.is_mobile == m).to_numpy() & (data.M >= FIRST).to_numpy()
    preds = []
    for name in CHOSEN[m]:
        kind = MEMBERS[name]; cols = COLS[m] + (NETC if name.endswith('network') else [])
        preds.append(np.mean([fit_predict(kind, m, cols, L, test.loc[b], seed) for seed in (0, 1)], axis=0)); log(f'final {NAME[m]} {name} trained')
    score[b] = np.mean(preds, axis=0)
sub = pd.DataFrame({'msisdn': test.index, 'score': score})
assert sub.msisdn.is_unique and len(sub) == 47_750 and sub.score.notna().all()
out = Path.home() / 'submission_t1_v7.csv'; sub.to_csv(out, index=False)
log(f'{out} written: {len(sub):,} customers, {(score == 0).mean():.0%} score 0, mean score mobile {score[(test.is_mobile == 1).to_numpy()].mean():.4f} MAXBOX {score[(test.is_mobile == 0).to_numpy()].mean():.4f}')
