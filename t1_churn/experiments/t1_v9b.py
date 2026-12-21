# v9: mobile CatBoost with the v6 tuned settings on the v7 features. CV on the usual hidden customers; vote checked against v8
# (LightGBM v7 + CatBoost v6). If a vote wins in >= 80 % of draws: ~/submission_t1_v9.csv (MAXBOX unchanged from v8). Scores only
import json, time, numpy as np, pandas as pd, lightgbm as lgb, warnings; warnings.filterwarnings('ignore')
from catboost import CatBoostClassifier
from pathlib import Path
from t1_common import load, folds, masks, AP, HERE
t0 = time.time(); log = lambda s: print(f'[{time.time() - t0:5.0f}s] {s}', flush=True)
data, test, meta, COLS = load(); LAST, FIRST = meta['LAST'], meta['FIRST']
CAT = dict(iterations=700, learning_rate=.051, depth=8, l2_leaf_reg=35.874, rsm=.323)
LG = json.load(open(HERE / 'tables/best_mobile.json'))['lgbm']['params']
TEXT = lambda X: X.assign(**{c: X[c].astype(object).where(X[c].notna(), 'empty').astype(str) for c in X.select_dtypes('category').columns})
cols_of = lambda L: [c for c in COLS[1] if data.loc[L, c].nunique() > 1]
def cat(L, src, H, seed):
    cols = cols_of(L); XL = data.loc[L, cols]; text = list(XL.select_dtypes('category').columns)
    return CatBoostClassifier(**CAT, border_count=64, random_seed=seed, verbose=0, allow_writing_files=False, thread_count=8).fit(
        TEXT(XL), data.target[L].astype(int), cat_features=text).predict_proba(TEXT(src.loc[H, cols]))[:, 1]
def lgbm(L, src, H, seed):
    cols = cols_of(L)
    return lgb.LGBMClassifier(**LG, subsample_freq=1, n_jobs=8, verbose=-1, random_state=seed).fit(
        data.loc[L, cols], data.target[L].astype(int)).predict_proba(src.loc[H, cols])[:, 1]

final_rows, FOLDS = folds(data, LAST)
y = final_rows.target.astype(int).to_numpy(); mob = (final_rows.is_mobile == 1).to_numpy()
o7 = pd.read_pickle(HERE / 'tables/t1_v7_oof.pkl').reindex(final_rows.index); o6 = pd.read_pickle(HERE / 'tables/t1_v6_oof.pkl').reindex(final_rows.index)
new = pd.Series(0.0, index=final_rows.index)
for i, hidden in enumerate(FOLDS):
    L, H = masks(data, hidden, 1, FIRST, LAST); new[data.index[H]] = cat(L, data, H, 0); log(f'fold {i} mobile CatBoost done')
a, c6, cn = o7.lgbm.to_numpy(), o6.catboost.to_numpy(), new.to_numpy()
v8 = .5 * a + .5 * c6
cands = {'B: LightGBM v7 + new CatBoost': .5 * a + .5 * cn, 'C: LightGBM v7 + CatBoost v6 + new CatBoost': (a + c6 + cn) / 3}
print(f'mobile singles: CatBoost v6 {AP(y[mob], c6[mob]):.4f} | new CatBoost {AP(y[mob], cn[mob]):.4f} | v8 mobile vote {AP(y[mob], v8[mob]):.4f}')
draws = [np.random.default_rng(s).integers(0, len(y), len(y)) for s in range(300)]
best, best_win = None, 0
for name, p in cands.items():
    full = np.where(mob, p, v8); g = np.array([AP(y[d], full[d]) - AP(y[d], v8[d]) for d in draws])
    print(f'{name}: mobile {AP(y[mob], p[mob]):.4f} | all {AP(y, full):.4f} vs v8 {AP(y, v8):.4f} -> {g.mean():+.4f} [{np.quantile(g, .05):+.4f}, {np.quantile(g, .95):+.4f}], better in {(g > 0).mean():.0%}', flush=True)
    if (g > 0).mean() >= .8 and (g > 0).mean() > best_win: best, best_win = name, (g > 0).mean()
if best is None: log('no vote beats v8 in >= 80 % of draws -> no v9'); raise SystemExit
log(f'chosen: {best}')
s8 = pd.read_csv(Path.home() / 'submission_t1_v8.csv', dtype={'msisdn': str}).set_index('msisdn').score.reindex(test.index)
H = ((test.is_mobile == 1) & (test.at_risk == 1)).to_numpy()
L = (data.at_risk == 1).to_numpy() & (data.is_mobile == 1).to_numpy() & (data.M >= FIRST).to_numpy()
lg = np.mean([lgbm(L, test, H, s) for s in (0, 1, 2)], axis=0); log('final LightGBM trained')
c6t = 2 * s8.to_numpy()[H] - lg                      # v8 mobile = 0.5 LightGBM + 0.5 CatBoost v6
print(f'check: rebuilt CatBoost v6 in [{c6t.min():.4f}, {c6t.max():.4f}], correlation with LightGBM {np.corrcoef(lg, c6t)[0, 1]:.4f}', flush=True)
cnt = np.mean([cat(L, test, H, s) for s in (0, 1, 2)], axis=0); log('final new CatBoost trained')
score = s8.to_numpy().copy()
score[H] = np.clip(.5 * lg + .5 * cnt if best.startswith('B') else (lg + c6t + cnt) / 3, 0, 1)
sub = pd.DataFrame({'msisdn': test.index, 'score': score})
assert sub.msisdn.is_unique and len(sub) == 47_750 and sub.score.notna().all()
sub.to_csv(Path.home() / 'submission_t1_v9.csv', index=False); log(f'~/submission_t1_v9.csv written, mean mobile {score[(test.is_mobile == 1).to_numpy()].mean():.4f}')
