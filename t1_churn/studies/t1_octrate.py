# October churn rate of the OTHER train customers of the same group (shop, site, shop x start month...), known from train.csv.
# Honest: hidden customers only see the other folds' answers; training rows leave their own answer out. Prints scores only
import sys, numpy as np, pandas as pd, lightgbm as lgb, warnings; warnings.filterwarnings('ignore')
from sklearn.metrics import average_precision_score as AP
from sklearn.model_selection import StratifiedKFold
threads = int(sys.argv[1]) if len(sys.argv) > 1 else 4
f = pd.read_pickle('tables/study.pkl'); y = f.target.astype(int)
h = pd.read_pickle('tables/bss_2026.pkl'); h = h[h.month == 202609].drop_duplicates('msisdn'); h.index = h.msisdn.astype(str)
h = h.reindex(f.index)
G = pd.DataFrame(index=f.index)
G['shop'] = h.entity_name.astype(str); G['site'] = h.site.astype(str); G['offer'] = h.offer_name.astype(str); G['gov'] = h.localisation.astype(str)
G['start'] = (202609 // 100 * 12 + 202609 % 100 - h.life_time.fillna(-99)).astype(int).astype(str)      # activation month
G['shop_type'] = h.entity_type_name.astype(str)
GROUPS = {'shop': ['shop'], 'site': ['site'], 'offer': ['offer'], 'shop_start': ['shop', 'start'], 'site_start': ['site', 'start'], 'offer_start': ['offer', 'start'],
          'shop_offer': ['shop', 'offer'], 'start': ['start'], 'gov_offer': ['gov', 'offer'], 'shop_start_offer': ['shop', 'start', 'offer']}
prod = f.is_mobile.astype(int).astype(str)
strat = prod + '_' + y.astype(str)
keys = {n: prod + '|' + G[c].agg('|'.join, axis=1) for n, c in GROUPS.items()}

def rates_from(source, k=10):
    """October churn rate of the customers in `source` (boolean), per group, for every customer. Smoothed towards the product mean."""
    yk = y.where(source); base = yk.groupby(prod).transform('mean'); out = {}
    for n, key in keys.items():
        s = yk.groupby(key).transform('sum'); c = yk.notna().groupby(key).transform('sum')
        out[f'oct_{n}'] = ((s + k * base) / (c + k)).to_numpy('float32'); out[f'oct_{n}_n'] = c.to_numpy('float32')
    return pd.DataFrame(out, index=f.index)

def oct_rates(known, inner=5):
    """Known customers: out-of-fold rates (5 inner folds, never their own answer). Others: rates from all known customers."""
    R = rates_from(known); idx = np.flatnonzero(known.to_numpy())
    for _, part in StratifiedKFold(inner, shuffle=True, random_state=1).split(idx, strat.to_numpy()[idx]):
        rows = idx[part]; src = known.copy(); src.iloc[rows] = False
        R.iloc[rows] = rates_from(src).iloc[rows].to_numpy()
    return R

ban = ['target', 'is_mobile', 'at_risk', 'M'] + [c for c in f if c.startswith(('id_', 'new_'))]
X = f.drop(columns=[c for c in ban if c in f]).copy()
for c in X.select_dtypes(exclude='number'): X[c] = X[c].astype('category').cat.codes.replace(-1, np.nan)
X = X.astype('float32').replace([np.inf, -np.inf], np.nan); base_cols = list(X)
risk = (f.at_risk == 1).to_numpy(); mob = (f.is_mobile == 1).to_numpy(); yv = y.to_numpy()
P = {'v5 features': np.zeros(len(f)), '+ October group rates': np.zeros(len(f))}; SINGLE = np.zeros(len(f))
for tr, te in StratifiedKFold(3, shuffle=True, random_state=0).split(f, strat):
    known = pd.Series(False, index=f.index); known.iloc[tr] = True
    R = oct_rates(known); XX = pd.concat([X, R], axis=1)
    SINGLE[te] = R['oct_shop_start'].to_numpy()[te]
    for m in (1, 0):
        a = np.intersect1d(tr, np.flatnonzero(risk & (mob == bool(m)))); b = np.intersect1d(te, np.flatnonzero(risk & (mob == bool(m))))
        for label, cols in (('v5 features', base_cols), ('+ October group rates', base_cols + list(R))):
            for seed in (0, 1):
                mdl = lgb.LGBMClassifier(n_estimators=300, learning_rate=.03, num_leaves=15, min_child_samples=60, subsample=.8, subsample_freq=1, colsample_bytree=.4,
                                         reg_lambda=10, n_jobs=threads, random_state=seed, verbose=-1).fit(XX.iloc[a][cols], y.iloc[a])
                P[label][b] += mdl.predict_proba(XX.iloc[b][cols])[:, 1] / 2
            if label.startswith('+') and m == 1:
                g = pd.Series(mdl.booster_.feature_importance('gain'), index=cols); g = g / g.sum()
                print('mobile, share of gain:', ', '.join(f'{c} {v:.1%}' for c, v in g[list(R)].nlargest(5).items()), flush=True)
    print('fold done', flush=True)
SINGLE = np.where(risk, SINGLE, 0)
print(f'\nshop x start month October rate ALONE (customers at risk): all {AP(yv, SINGLE):.4f} | mobile {AP(yv[mob], SINGLE[mob]):.4f} | MAXBOX {AP(yv[~mob], SINGLE[~mob]):.4f}')
for label, p in P.items(): print(f'{label:24s} all {AP(yv, p):.4f} | mobile {AP(yv[mob], p[mob]):.4f} | MAXBOX {AP(yv[~mob], p[~mob]):.4f}')
draws = [np.random.default_rng(s).integers(0, len(yv), len(yv)) for s in range(200)]
g = np.array([AP(yv[d], P['+ October group rates'][d]) - AP(yv[d], P['v5 features'][d]) for d in draws])
print(f'gain {g.mean():+.4f} [{np.quantile(g, .05):+.4f}, {np.quantile(g, .95):+.4f}] better in {(g > 0).mean():.0%}')
