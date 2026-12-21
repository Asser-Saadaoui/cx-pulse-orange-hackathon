# Tuned LightGBM (v7 features and settings) with more weight on the September rows (September -> October = the real task).
# Same hidden customers as v1...v8. Prints scores only. usage: python t1_sept.py threads
import sys, json, time, numpy as np, pandas as pd, lightgbm as lgb, warnings; warnings.filterwarnings('ignore')
from t1_common import load, folds, masks, AP, HERE, NAME
threads = int(sys.argv[1]); t0 = time.time(); log = lambda s: print(f'[{time.time() - t0:5.0f}s] {s}', flush=True)
data, test, meta, COLS = load(); LAST, FIRST = meta['LAST'], meta['FIRST']
B = {p: json.load(open(HERE / f'tables/best_{p}.json'))['lgbm']['params'] for p in ('mobile', 'MAXBOX')}
final_rows, FOLDS = folds(data, LAST)
y = final_rows.target.astype(int).to_numpy(); mob = (final_rows.is_mobile == 1).to_numpy()
WEIGHTS = (1, 2, 4)
P = {w: pd.Series(0.0, index=final_rows.index) for w in WEIGHTS}
sep = (data.M == LAST).to_numpy()
for i, hidden in enumerate(FOLDS):
    for m in (1, 0):
        L, H = masks(data, hidden, m, FIRST, LAST)
        XL, yL, XH = data.loc[L, COLS[m]], data.target[L].astype(int), data.loc[H, COLS[m]]
        for w in WEIGHTS:
            P[w][data.index[H]] = lgb.LGBMClassifier(**B[NAME[m]], subsample_freq=1, n_jobs=threads, verbose=-1, random_state=0).fit(
                XL, yL, sample_weight=np.where(sep[L], w, 1)).predict_proba(XH)[:, 1]
        log(f'fold {i} {NAME[m]} done')
draws = [np.random.default_rng(s).integers(0, len(y), len(y)) for s in range(300)]
base = P[1].to_numpy()
print('\nSeptember weight | all | mobile | MAXBOX | vs x1: mean, better in (all) | mobile better | MAXBOX better')
for w in WEIGHTS:
    p = P[w].to_numpy(); line = f'  x{w}  {AP(y, p):.4f} | {AP(y[mob], p[mob]):.4f} | {AP(y[~mob], p[~mob]):.4f}'
    if w != 1:
        g = np.array([AP(y[d], p[d]) - AP(y[d], base[d]) for d in draws])
        gm = np.array([AP(y[d][mob[d]], p[d][mob[d]]) - AP(y[d][mob[d]], base[d][mob[d]]) for d in draws[:150]])
        gx = np.array([AP(y[d][~mob[d]], p[d][~mob[d]]) - AP(y[d][~mob[d]], base[d][~mob[d]]) for d in draws[:150]])
        line += f' | {g.mean():+.4f}, {(g > 0).mean():.0%} | {gm.mean():+.4f} {(gm > 0).mean():.0%} | {gx.mean():+.4f} {(gx > 0).mean():.0%}'
    print(line)
log('done')
