# Shared by t1_optuna.py and t1_v7.py: v5 table + rates relative to the month - noise features, same CV as v1...v6
import json, re, numpy as np, pandas as pd
from pathlib import Path
from sklearn.metrics import average_precision_score as AP
from sklearn.model_selection import StratifiedKFold
HERE = Path(__file__).parent
NAME = {1: 'mobile', 0: 'MAXBOX'}
NOISE = json.load(open(HERE / 'noise.json'))

def rate_columns(d):
    return [c for c in d if c.startswith(('rate_', 'v3_rate_', 's_rate_', 'p_risk_')) or c in ('s_offer_rate', 's_gov_rate', 's_run_rate') or re.match(r'c_\w+_rate(_1m)?$', c)]

def load():
    data = pd.read_pickle(HERE / 'tables/train_table.pkl'); test = pd.read_pickle(HERE / 'tables/test_table.pkl'); meta = pd.read_pickle(HERE / 'tables/table_meta.pkl')
    LAST = meta['LAST']; r = data[data.at_risk == 1]
    for c in rate_columns(data):                                     # each group rate / average of the same product and month
        mean = r.groupby(['is_mobile', 'M'])[c].mean()
        data[c] = (data[c].to_numpy() / mean.reindex(pd.MultiIndex.from_arrays([data.is_mobile.to_numpy(), data.M.to_numpy()])).to_numpy()).astype('float32')
        test[c] = (test[c].to_numpy() / mean.reindex(pd.MultiIndex.from_arrays([test.is_mobile.to_numpy(), np.full(len(test), LAST)])).to_numpy()).astype('float32')
    cols = {m: [c for c in meta['BASE'][m] if c not in NOISE[NAME[m]]] for m in (1, 0)}
    return data, test, meta, cols

def folds(data, LAST, seed=0):
    sept = (data.M == LAST).to_numpy()
    final_rows = data.loc[sept, ['target', 'is_mobile']]
    strata = final_rows.is_mobile.astype(int).astype(str) + '_' + final_rows.target.astype(int).astype(str)
    return final_rows, [final_rows.index[h] for _, h in StratifiedKFold(3, shuffle=True, random_state=seed).split(final_rows, strata)]

def masks(data, hidden, m, FIRST, LAST):
    """Rows to learn from (other customers, at risk, product m) and hidden September rows to predict."""
    risk = (data.at_risk == 1).to_numpy(); prod = (data.is_mobile == m).to_numpy(); inh = data.index.isin(hidden)
    return ~inh & risk & prod & (data.M >= FIRST).to_numpy(), inh & risk & prod & (data.M == LAST).to_numpy()

def as_codes(X):
    """Text categories -> numbers (XGBoost)."""
    return X.assign(**{c: X[c].cat.codes.astype('float32') for c in X.select_dtypes('category').columns})
