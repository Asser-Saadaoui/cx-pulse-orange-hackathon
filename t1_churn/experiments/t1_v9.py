# v9 = v8 with the LightGBM trained with more weight on September (per product). v8 = 0.5 LightGBM v7 + 0.5 CatBoost v6,
# so v9 = v8 + 0.5 * (new LightGBM - old LightGBM). usage: python t1_v9.py weight_mobile weight_maxbox. Prints scores only
import sys, json, time, numpy as np, pandas as pd, lightgbm as lgb, warnings; warnings.filterwarnings('ignore')
from pathlib import Path
from t1_common import load, folds, masks, AP, HERE, NAME
W = {1: float(sys.argv[1]), 0: float(sys.argv[2])}; t0 = time.time(); log = lambda s: print(f'[{time.time() - t0:5.0f}s] {s}', flush=True)
data, test, meta, COLS = load(); LAST, FIRST = meta['LAST'], meta['FIRST']
B = {p: json.load(open(HERE / f'tables/best_{p}.json'))['lgbm']['params'] for p in ('mobile', 'MAXBOX')}
sep = (data.M == LAST).to_numpy()
model = lambda m, seed: lgb.LGBMClassifier(**B[NAME[m]], subsample_freq=1, n_jobs=8, verbose=-1, random_state=seed)

# 1. CV of the vote, same hidden customers
final_rows, FOLDS = folds(data, LAST)
y = final_rows.target.astype(int).to_numpy(); mob = (final_rows.is_mobile == 1).to_numpy()
o7 = pd.read_pickle(HERE / 'tables/t1_v7_oof.pkl').reindex(final_rows.index); o6 = pd.read_pickle(HERE / 'tables/t1_v6_oof.pkl').reindex(final_rows.index)
new = pd.Series(0.0, index=final_rows.index)
for hidden in FOLDS:
    for m in (1, 0):
        L, H = masks(data, hidden, m, FIRST, LAST)
        new[data.index[H]] = model(m, 0).fit(data.loc[L, COLS[m]], data.target[L].astype(int), sample_weight=np.where(sep[L], W[m], 1)).predict_proba(data.loc[H, COLS[m]])[:, 1]
v8 = (.5 * o7.lgbm + .5 * o6.catboost).to_numpy(); v9 = (.5 * new + .5 * o6.catboost).to_numpy()
draws = [np.random.default_rng(s).integers(0, len(y), len(y)) for s in range(300)]
g = np.array([AP(y[d], v9[d]) - AP(y[d], v8[d]) for d in draws])
print(f'CV  v8 {AP(y, v8):.4f} (mobile {AP(y[mob], v8[mob]):.4f}, MAXBOX {AP(y[~mob], v8[~mob]):.4f})')
print(f'CV  v9 {AP(y, v9):.4f} (mobile {AP(y[mob], v9[mob]):.4f}, MAXBOX {AP(y[~mob], v9[~mob]):.4f}) | v9 - v8 {g.mean():+.4f} [{np.quantile(g, .05):+.4f}, {np.quantile(g, .95):+.4f}], better in {(g > 0).mean():.0%}', flush=True)

# 2. swap the LightGBM in v8's scores
s8 = pd.read_csv(Path.home() / 'submission_t1_v8.csv', dtype={'msisdn': str}).set_index('msisdn').score.reindex(test.index)
score = s8.to_numpy().copy()
for m in (1, 0):
    H = ((test.is_mobile == m) & (test.at_risk == 1)).to_numpy()
    L = (data.at_risk == 1).to_numpy() & (data.is_mobile == m).to_numpy() & (data.M >= FIRST).to_numpy()
    if W[m] == 1: continue
    old = np.mean([model(m, s).fit(data.loc[L, COLS[m]], data.target[L].astype(int)).predict_proba(test.loc[H, COLS[m]])[:, 1] for s in (0, 1, 2)], axis=0)
    nw = np.mean([model(m, s).fit(data.loc[L, COLS[m]], data.target[L].astype(int), sample_weight=np.where(sep[L], W[m], 1)).predict_proba(test.loc[H, COLS[m]])[:, 1] for s in (0, 1, 2)], axis=0)
    score[H] = np.clip(score[H] + .5 * (nw - old), 0, 1); log(f'{NAME[m]} swapped (old vs new LightGBM correlation {np.corrcoef(old, nw)[0, 1]:.4f})')
sub = pd.DataFrame({'msisdn': test.index, 'score': score})
assert sub.msisdn.is_unique and len(sub) == 47_750 and sub.score.notna().all()
sub.to_csv(Path.home() / 'submission_t1_v9.csv', index=False); log('~/submission_t1_v9.csv written')
