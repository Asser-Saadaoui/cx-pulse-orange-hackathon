# T3 hints on T1: network of the home site, 2G/3G share and call quality (KPIs up to the end of month M) + site inventory.
# Honest test on the same hidden customers. Prints names, correlations and scores only
import time, numpy as np, pandas as pd, lightgbm as lgb, warnings; warnings.filterwarnings('ignore')
from sklearn.metrics import average_precision_score as AP
from sklearn.model_selection import StratifiedKFold
t0 = time.time(); log = lambda s: print(f'[{time.time() - t0:5.0f}s] {s}', flush=True)
data = pd.read_pickle('tables/train_table.pkl'); meta = pd.read_pickle('tables/table_meta.pkl')
LAST, FIRST, BASE = meta['LAST'], meta['FIRST'], meta['BASE']
net = pd.read_pickle('tables/net_site_month.pkl'); inv = pd.read_pickle('tables/net_site_inventory.pkl')
h = pd.read_pickle('tables/bss_2026.pkl')[['msisdn', 'month', 'site']].drop_duplicates(['msisdn', 'month'])
site_of = pd.Series(h.site.astype(str).str[:8].to_numpy(), index=pd.MultiIndex.from_arrays([h.msisdn.astype(str).to_numpy(), h.month.to_numpy()]))
s = site_of.reindex(pd.MultiIndex.from_arrays([data.index.to_numpy(), data.M.to_numpy()])).to_numpy()
log(f'home site found for {pd.notna(s).mean():.1%} of the rows')

NOW = ['data_23_share', 'voice_2g_share', 'g2_cssr', 'g2_cssr_data', 'g2_drop', 'g2_block', 'g2_lost', 'g2_ho', 'g3_thr', 'g3_cong', 'g3_ce_cong', 'g3_users',
       'g2_erl', 'g3_erl', 'g2_data', 'g3_data', 'g4_data', 'g5_data']
CHANGE = ['data_23_share', 'voice_2g_share', 'g2_cssr', 'g2_drop', 'g2_lost', 'g3_thr', 'g3_cong', 'g4_data']
at = lambda k: net.reindex(pd.MultiIndex.from_arrays([s, data.M.to_numpy() - k]))
cur = at(0); before = np.nanmean(np.stack([at(k)[CHANGE].to_numpy() for k in (1, 2, 3)]), axis=0)
KPI = pd.DataFrame({f'n_{c}': cur[c].to_numpy() for c in NOW}, index=data.index)
for i, c in enumerate(CHANGE): KPI[f'n_{c}_change'] = cur[c].to_numpy() - before[:, i]
INV = inv.reindex(s).set_axis(data.index)
NEW = pd.concat([KPI, INV], axis=1).astype('float32').replace([np.inf, -np.inf], np.nan)
log(f'{KPI.shape[1]} KPI features ({KPI.notna().mean().mean():.0%} filled), {INV.shape[1]} inventory features ({INV.notna().mean().mean():.0%} filled)')

# simple look: Spearman correlation with churn next month, September, customers at risk
risk = (data.at_risk == 1).to_numpy(); sept = (data.M == LAST).to_numpy()
for m, name in ((1, 'mobile'), (0, 'MAXBOX')):
    k = risk & sept & (data.is_mobile == m).to_numpy()
    r = NEW[k].rank().corrwith(data.target[k].astype(float).rank()).dropna()
    print(f'\n{name}: {int(k.sum()):,} customers at risk in September, chance level +-{2 / np.sqrt(k.sum()):.3f}. Strongest links with churn:')
    print(r.reindex(r.abs().sort_values(ascending=False).index).head(12).round(3).to_string())

X = pd.concat([data, NEW], axis=1)
final_rows = data.loc[sept, ['target', 'is_mobile']]
strata = final_rows.is_mobile.astype(int).astype(str) + '_' + final_rows.target.astype(int).astype(str)
folds = [hidden for _, hidden in StratifiedKFold(3, shuffle=True, random_state=0).split(final_rows, strata)]
y = final_rows.target.astype(int).to_numpy(); mob = (final_rows.is_mobile == 1).to_numpy()
PARAMS = dict(n_estimators=300, learning_rate=.05, num_leaves=31, min_child_samples=100, subsample=.8, subsample_freq=1, colsample_bytree=.4, reg_lambda=10, n_jobs=8, verbose=-1)
CONF = {'v5 features': [], '+ 2G/3G KPIs': list(KPI), '+ site inventory': list(INV), '+ both': list(KPI) + list(INV)}
P = {c: pd.Series(0.0, index=final_rows.index) for c in CONF}
GAIN = {}
for position in folds:
    hidden = final_rows.index[position]; learn = ~data.index.isin(hidden)
    for m in (1, 0):
        L = learn & risk & (data.is_mobile == m).to_numpy() & (data.M >= FIRST).to_numpy()
        H = sept & data.index.isin(hidden) & risk & (data.is_mobile == m).to_numpy()
        for label, extra in CONF.items():
            cols = [c for c in BASE[m] + extra if X.loc[L, c].nunique() > 1]; p = 0
            for seed in (0, 1):
                mdl = lgb.LGBMClassifier(**PARAMS, random_state=seed).fit(X.loc[L, cols], X.target[L].astype(int))
                p = p + mdl.predict_proba(X.loc[H, cols])[:, 1] / 2
            P[label][X.index[H]] = p
            if label == '+ both':
                g = pd.Series(mdl.booster_.feature_importance('gain'), index=cols); GAIN.setdefault(m, []).append((g / g.sum())[[c for c in extra if c in g]])
    log('fold done')
for m, name in ((1, 'mobile'), (0, 'MAXBOX')):
    g = pd.concat(GAIN[m], axis=1).mean(axis=1)
    print(f'{name}: the network features take {g.sum():.1%} of the gain; most used:', ', '.join(f'{c} {v:.1%}' for c, v in g.nlargest(6).items()))
tab = pd.DataFrame({c: {'all': AP(y, p.to_numpy()), 'mobile': AP(y[mob], p.to_numpy()[mob]), 'MAXBOX': AP(y[~mob], p.to_numpy()[~mob])} for c, p in P.items()}).T
tab['gain'] = tab['all'] - tab.loc['v5 features', 'all']; print('\n', tab.round(4).to_string())
draws = [np.random.default_rng(s_).integers(0, len(y), len(y)) for s_ in range(300)]
pb = P['v5 features'].to_numpy(); bb = np.array([AP(y[d], pb[d]) for d in draws])
print('\nchange vs v5 features over 300 draws: mean, 90 % range, share better (all) | MAXBOX mean, share better (100 draws)')
for c in list(CONF)[1:]:
    p = P[c].to_numpy(); g_ = np.array([AP(y[d], p[d]) for d in draws]) - bb
    gx = np.array([AP(y[d][~mob[d]], p[d][~mob[d]]) - AP(y[d][~mob[d]], pb[d][~mob[d]]) for d in draws[:100]])
    print(f'  {c:20s} {g_.mean():+.4f} [{np.quantile(g_, .05):+.4f}, {np.quantile(g_, .95):+.4f}] better {(g_ > 0).mean():.0%} | MAXBOX {gx.mean():+.4f} better {(gx > 0).mean():.0%}')
NEW.to_pickle('tables/net_features.pkl'); log('done')
