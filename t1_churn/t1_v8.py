# T1 v8: vote across versions. Candidates = the v6 models (v5 features, v6 settings) and the v7 models (relative rates - noise,
# Optuna settings). 1) choose the vote per product on the usual split, 2) train the chosen models on everybody (3 seeds) and write
# ~/submission_t1_v8.csv, 3) check v8 against the v6+v7 average on a second split. Prints scores only
import json, time, numpy as np, pandas as pd, lightgbm as lgb, xgboost as xgb, warnings; warnings.filterwarnings('ignore')
from catboost import CatBoostClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from pathlib import Path
from t1_common import load, folds, masks, as_codes, AP, HERE, NAME
t0 = time.time(); log = lambda s: print(f'[{time.time() - t0:5.0f}s] {s}', flush=True)
data7, test7, meta, COLS7 = load(); LAST, FIRST, BASE = meta['LAST'], meta['FIRST'], meta['BASE']
data6 = pd.read_pickle(HERE / 'tables/train_table.pkl'); test6 = pd.read_pickle(HERE / 'tables/test_table.pkl')
assert (data6.index == data7.index).all()
B7 = {p: json.load(open(HERE / f'tables/best_{p}.json')) for p in ('mobile', 'MAXBOX')}
P7 = {k: {m: B7[NAME[m]][k]['params'] for m in (1, 0)} for k in ('lgbm', 'xgboost')}
P6 = {'lgbm': {1: dict(n_estimators=400, learning_rate=.028, num_leaves=61, min_child_samples=283, subsample=.875, colsample_bytree=.108, reg_lambda=1.129),
               0: dict(n_estimators=600, learning_rate=.021, num_leaves=21, min_child_samples=112, subsample=.963, colsample_bytree=.395, reg_lambda=15.815)},
      'catboost': {1: dict(iterations=700, learning_rate=.051, depth=8, l2_leaf_reg=35.874, rsm=.323), 0: dict(iterations=500, learning_rate=.06, depth=6, l2_leaf_reg=8, rsm=.4)},
      'xgboost': {m: dict(n_estimators=400, learning_rate=.04, max_depth=6, min_child_weight=5, subsample=.8, colsample_bytree=.4, reg_lambda=10) for m in (1, 0)},
      'extratrees': {m: dict(n_estimators=300, min_samples_leaf=6, max_features=.3, max_samples=.6) for m in (1, 0)},
      'forest': {m: dict(n_estimators=300, min_samples_leaf=8, max_features=.12, max_samples=.35) for m in (1, 0)}}
CAT7 = dict(iterations=500, learning_rate=.06, depth=6, l2_leaf_reg=8, rsm=.4)
# member -> (version, kind)
MEMBERS = {'lgbm7': (7, 'lgbm'), 'xgboost7': (7, 'xgboost'), 'catboost7': (7, 'catboost'),
           'lgbm6': (6, 'lgbm'), 'catboost6': (6, 'catboost'), 'xgboost6': (6, 'xgboost'), 'extratrees6': (6, 'extratrees'), 'forest6': (6, 'forest')}
TEXT = lambda X: X.assign(**{c: X[c].astype(object).where(X[c].notna(), 'empty').astype(str) for c in X.select_dtypes('category').columns})

def fit_predict(member, m, L, H, seed=0, test=False):
    v, kind = MEMBERS[member]; D = data7 if v == 7 else data6; T = (test7 if v == 7 else test6) if test else D
    cols = [c for c in (COLS7[m] if v == 7 else BASE[m]) if D.loc[L, c].nunique() > 1]
    XL, XH, yL = D.loc[L, cols], T.loc[H, cols], D.target[L].astype(int)
    if kind == 'lgbm':
        p = P7['lgbm'][m] if v == 7 else P6['lgbm'][m]
        return lgb.LGBMClassifier(**p, subsample_freq=1, n_jobs=8, verbose=-1, random_state=seed).fit(XL, yL).predict_proba(XH)[:, 1]
    if kind == 'xgboost':
        p = P7['xgboost'][m] if v == 7 else P6['xgboost'][m]
        return xgb.XGBClassifier(**p, tree_method='hist', n_jobs=8, random_state=seed).fit(as_codes(XL), yL).predict_proba(as_codes(XH))[:, 1]
    if kind == 'catboost':
        p = CAT7 if v == 7 else P6['catboost'][m]; text = list(XL.select_dtypes('category').columns)
        return CatBoostClassifier(**p, border_count=64, random_seed=seed, verbose=0, allow_writing_files=False, thread_count=8).fit(TEXT(XL), yL, cat_features=text).predict_proba(TEXT(XH))[:, 1]
    num = lambda X: as_codes(X).astype('float32').replace([np.inf, -np.inf], np.nan).fillna(-1)
    maker = ExtraTreesClassifier if kind == 'extratrees' else RandomForestClassifier
    return maker(**P6[kind][m], bootstrap=True, n_jobs=8, random_state=seed).fit(num(XL), yL).predict_proba(num(XH))[:, 1]

# ---------- 1. choose the vote on the usual split (saved predictions)
final_rows, FOLDS = folds(data7, LAST)
y = final_rows.target.astype(int).to_numpy(); mob = (final_rows.is_mobile == 1).to_numpy()
o7 = pd.read_pickle(HERE / 'tables/t1_v7_oof.pkl').reindex(final_rows.index); o6 = pd.read_pickle(HERE / 'tables/t1_v6_oof.pkl').reindex(final_rows.index)
OOF0 = pd.DataFrame({'lgbm7': o7.lgbm, 'xgboost7': o7.xgboost, 'catboost7': o7.catboost, 'lgbm6': o6.lgbm, 'catboost6': o6.catboost,
                     'xgboost6': o6.xgboost, 'extratrees6': o6.extratrees, 'forest6': o6.forest})
V6 = {1: ['lgbm6', 'catboost6', 'xgboost6', 'extratrees6'], 0: ['lgbm6', 'catboost6', 'xgboost6']}
V7 = {1: ['lgbm7', 'xgboost7', 'catboost7'], 0: ['lgbm7', 'catboost7']}
def combine(O, rule):
    out = np.zeros(len(O))
    for m in (1, 0):
        k = mob if m == 1 else ~mob; out[k] = rule(O.loc[k], m)
    return out
v67 = lambda O: combine(O, lambda d, m: .5 * d[V6[m]].mean(axis=1) + .5 * d[V7[m]].mean(axis=1))
CHOSEN = {}
for m in (1, 0):
    k = mob if m == 1 else ~mob; s = lambda g: AP(y[k], OOF0.loc[k, g].mean(axis=1).to_numpy())
    order = sorted(OOF0, key=lambda c: -s([c])); chosen = [order[0]]
    for c in order[1:]:
        if s(chosen + [c]) > s(chosen) + .0005: chosen.append(c)
    CHOSEN[m] = chosen
    print(f'{NAME[m]}: singles', {c: round(s([c]), 4) for c in order}, f'-> vote {chosen} {s(chosen):.4f} | v6+v7 average {AP(y[k], v67(OOF0)[k]):.4f}')
v8 = lambda O: combine(O, lambda d, m: d[CHOSEN[m]].mean(axis=1))
draws = [np.random.default_rng(s).integers(0, len(y), len(y)) for s in range(300)]
def compare(a, b, label):
    g = np.array([AP(y[d], a[d]) - AP(y[d], b[d]) for d in draws])
    print(f'{label}: v8 {AP(y, a):.4f} vs v6+v7 {AP(y, b):.4f} -> {g.mean():+.4f} [{np.quantile(g, .05):+.4f}, {np.quantile(g, .95):+.4f}], v8 better in {(g > 0).mean():.0%}', flush=True)
compare(v8(OOF0), v67(OOF0), 'usual split (used to choose, a little optimistic)')

# ---------- 2. final models on everybody, 3 seeds (forests 1), submission
score = np.zeros(len(test7))
for m in (1, 0):
    H = ((test7.is_mobile == m) & (test7.at_risk == 1)).to_numpy()
    L = (data7.at_risk == 1).to_numpy() & (data7.is_mobile == m).to_numpy() & (data7.M >= FIRST).to_numpy()
    preds = []
    for member in CHOSEN[m]:
        seeds = (0,) if MEMBERS[member][1] in ('extratrees', 'forest') else (0, 1, 2)
        preds.append(np.mean([fit_predict(member, m, L, H, s_, test=True) for s_ in seeds], axis=0)); log(f'final {NAME[m]} {member} trained')
    score[H] = np.mean(preds, axis=0)
sub = pd.DataFrame({'msisdn': test7.index, 'score': score})
assert sub.msisdn.is_unique and len(sub) == 47_750 and sub.score.notna().all()
sub.to_csv(Path.home() / 'submission_t1_v8.csv', index=False)
log(f'~/submission_t1_v8.csv written: {(score == 0).mean():.0%} score 0, mean mobile {score[(test7.is_mobile == 1).to_numpy()].mean():.4f} MAXBOX {score[(test7.is_mobile == 0).to_numpy()].mean():.4f}')

# ---------- 3. second split: v8 vs v6+v7 on hidden customers never used to choose
final_rows1, FOLDS1 = folds(data7, LAST, seed=1)
assert (final_rows1.index == final_rows.index).all()
need = sorted(set(CHOSEN[1]) | set(CHOSEN[0]) | set(V6[1]) | set(V6[0]) | set(V7[1]) | set(V7[0]))
OOF1 = pd.DataFrame(0.0, index=final_rows.index, columns=need)
for i, hidden in enumerate(FOLDS1):
    for m in (1, 0):
        L, H = masks(data7, hidden, m, FIRST, LAST)
        for member in need:
            if member in CHOSEN[m] or member in V6[m] or member in V7[m]: OOF1.loc[data7.index[H], member] = fit_predict(member, m, L, H)
        log(f'second split, fold {i} {NAME[m]} done')
OOF1.to_pickle(HERE / 'tables/t1_v8_oof_split1.pkl')
compare(v8(OOF1), v67(OOF1), 'second split (never used to choose)')
for m in (1, 0):
    k = mob if m == 1 else ~mob; print(f'  {NAME[m]}: v8 {AP(y[k], v8(OOF1)[k]):.4f} | v6+v7 {AP(y[k], v67(OOF1)[k]):.4f}')
log('done')
