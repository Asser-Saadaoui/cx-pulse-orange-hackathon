# Optuna for one product: LightGBM then XGBoost, each with a time budget. Objective = PR-AUC of the product on the hidden
# September customers (same 3 folds as v1...v6), customers not at risk = 0. Bad trials stop after the first fold.
# usage: python t1_optuna.py mobile|MAXBOX minutes_lgbm minutes_xgb threads.  Prints scores and settings only
import sys, json, time, numpy as np, pandas as pd, lightgbm as lgb, xgboost as xgb, optuna, warnings; warnings.filterwarnings('ignore')
from t1_common import load, folds, masks, as_codes, AP, HERE
product, min_lgb, min_xgb, threads = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4])
m = 1 if product == 'mobile' else 0
t0 = time.time(); log = lambda s: print(f'[{time.time() - t0:5.0f}s] {s}', flush=True)
data, test, meta, COLS = load(); LAST, FIRST = meta['LAST'], meta['FIRST']; cols = COLS[m]
final_rows, FOLDS = folds(data, LAST)
own = (final_rows.is_mobile == m).to_numpy(); y_own = final_rows.target.astype(int).to_numpy()[own]
SPLITS = []
for hidden in FOLDS:
    L, H = masks(data, hidden, m, FIRST, LAST)
    SPLITS.append((L, H))
X_all = data[cols]; y_all = data.target.astype(int)
log(f'{product}: {len(cols)} features, {own.sum():,} customers scored')

def score_folds(make, trial=None, codes=False):
    p = pd.Series(0.0, index=final_rows.index); done = np.zeros(len(final_rows), bool)
    X = as_codes(X_all) if codes else X_all
    for i, (L, H) in enumerate(SPLITS):
        idx = data.index[H]; p[idx] = make().fit(X[L], y_all[L]).predict_proba(X[H])[:, 1]
        done |= final_rows.index.isin(FOLDS[i])
        if trial is not None and i < 2:
            k = done & own; trial.report(AP(final_rows.target.to_numpy()[k], p.to_numpy()[k]), i)
            if trial.should_prune(): raise optuna.TrialPruned()
    return AP(y_own, p.to_numpy()[own])

SPACES = {
    'lgbm': (lambda t: dict(n_estimators=t.suggest_int('n_estimators', 250, 900, step=50), learning_rate=t.suggest_float('learning_rate', .015, .1, log=True),
                            num_leaves=t.suggest_int('num_leaves', 15, 127, log=True), min_child_samples=t.suggest_int('min_child_samples', 20, 500, log=True),
                            colsample_bytree=t.suggest_float('colsample_bytree', .15, .8), subsample=t.suggest_float('subsample', .5, 1.0), subsample_freq=1,
                            reg_lambda=t.suggest_float('reg_lambda', .1, 50, log=True), min_split_gain=t.suggest_float('min_split_gain', 0, .5)),
             lambda p: lgb.LGBMClassifier(**p, n_jobs=threads, verbose=-1, random_state=0), False,
             dict(n_estimators=500, learning_rate=.03, num_leaves=31, min_child_samples=100, colsample_bytree=.4, subsample=.8, reg_lambda=10, min_split_gain=0)),
    'xgboost': (lambda t: dict(n_estimators=t.suggest_int('n_estimators', 200, 800, step=50), learning_rate=t.suggest_float('learning_rate', .015, .1, log=True),
                               max_depth=t.suggest_int('max_depth', 3, 9), min_child_weight=t.suggest_float('min_child_weight', 1, 60, log=True),
                               colsample_bytree=t.suggest_float('colsample_bytree', .15, .8), subsample=t.suggest_float('subsample', .5, 1.0),
                               reg_lambda=t.suggest_float('reg_lambda', .1, 50, log=True), gamma=t.suggest_float('gamma', 0, 3)),
                lambda p: xgb.XGBClassifier(**p, tree_method='hist', n_jobs=threads, random_state=0), True,
                dict(n_estimators=400, learning_rate=.04, max_depth=6, min_child_weight=5, colsample_bytree=.4, subsample=.8, reg_lambda=10, gamma=0))}
BEST = {}
for kind, minutes in (('lgbm', min_lgb), ('xgboost', min_xgb)):
    space, maker, codes, start = SPACES[kind]
    study = optuna.create_study(direction='maximize', study_name=f'{product}_{kind}', storage=f'sqlite:///{HERE}/tables/optuna_t1.db', load_if_exists=True,
                                sampler=optuna.samplers.TPESampler(multivariate=True, seed=0), pruner=optuna.pruners.MedianPruner(n_startup_trials=4, n_warmup_steps=0))
    if len(study.trials) == 0: study.enqueue_trial(start)                          # the v5 settings are trial 0
    def objective(t):
        p = space(t); s = score_folds(lambda: maker(p), t, codes); log(f'  {kind} trial {t.number}: {s:.4f}'); return s
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study.optimize(objective, timeout=minutes * 60, catch=(Exception,))
    ok = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    v5 = next((t.value for t in ok if t.number == 0), None)
    BEST[kind] = {'params': study.best_params, 'score': study.best_value, 'v5_settings': v5, 'trials': len(study.trials), 'complete': len(ok)}
    log(f'{product} {kind}: best {study.best_value:.4f} (v5 settings {v5}) after {len(study.trials)} trials | {json.dumps(study.best_params)}')
json.dump(BEST, open(HERE / f'tables/best_{product}.json', 'w'), indent=1)
log('done')
