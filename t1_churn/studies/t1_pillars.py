# T3 logic on T1: engagement ladder + pillar scorecard from BSS months up to September.
# Signs and weights learned on Aug -> Sep churn, applied to September. Prints scores only
import time, numpy as np, pandas as pd, lightgbm as lgb, warnings; warnings.filterwarnings('ignore')
from sklearn.metrics import average_precision_score as AP
from sklearn.model_selection import StratifiedKFold
t0 = time.time()
f = pd.read_pickle('tables/study.pkl'); y = f.target.astype(int)
h = pd.read_pickle('tables/bss_2026.pkl').drop_duplicates(['msisdn', 'month'])
h = h[h.month.between(202601, 202609)]; h['id'] = h.msisdn.astype(str); h = h[h.id.isin(f.index)]
st = h.contract_status.astype(str).str.lower().str[:1]
used = (h.flag_30 == 1).to_numpy()
h['ladder'] = np.select([(st == 'd') & ~used, (st == 's') & ~used, (st == 'a') & ~used, (st == 'a') & used, (st == 's') & used], [-.5, -.25, 0, 1, 2], np.nan)
h['off'] = st.isin(['s', 'd']).astype(float)
h['on'] = np.where(h.is_mobile == 1, h.flag_30 == 1, st == 'a').astype(float)
taken = [c for c in h if c.startswith('montant_achat_sos')]; repaid = [c for c in h if c.startswith('montant_remb_sos')]
h['sos_net'] = h[taken].sum(axis=1) - h[repaid].sum(axis=1)
M = list(range(202601, 202610))
W = {c: h.pivot(index='id', columns='month', values=c).reindex(index=f.index, columns=M).to_numpy(dtype='float64')
     for c in ['ladder', 'on', 'off', 'total_contacts', 'incoming_contacts', 'revenu_total', 'total_recharge', 'sos_net', 'churn']}
L = {c: np.log1p(np.clip(np.nan_to_num(W[c]), 0, None)) for c in ('total_contacts', 'incoming_contacts', 'revenu_total', 'total_recharge')}
mob = (f.is_mobile == 1).to_numpy()

def indicators(j):
    """Everything known at the end of month index j (Aug = 7, Sep = 8). Higher value = whatever it measures; signs come later."""
    on = np.nan_to_num(W['on'][:, :j + 1]); win = slice(max(0, j - 5), j + 1)
    run = np.zeros(len(f))
    for k in range(j + 1): run = np.where(on[:, k] == 1, run + 1, 0)
    sw = np.diff(on, axis=1)
    rank = lambda v: pd.Series(v).groupby(mob).rank(pct=True).to_numpy()
    rev = L['revenu_total'][:, win]
    off = on[:, ::-1] == 0
    return {
        'A': {'ladder': W['ladder'][:, j], 'ladder_change': W['ladder'][:, j] - W['ladder'][:, j - 1],
              'suspended_used_months': (W['ladder'][:, win] == 2).sum(1), 'contacts_rank': rank(L['total_contacts'][:, j]),
              'incoming_rank': rank(L['incoming_contacts'][:, j]), 'active_streak': run},
        'B': {'revenue_swing': L['revenu_total'][:, j] - L['revenu_total'][:, j - 3:j].mean(1), 'revenue_volatility': rev.std(1) / (rev.mean(1) + .1),
              'topup_months': (np.nan_to_num(W['total_recharge'][:, win]) > 0).sum(1), 'sos_debt': np.nan_to_num(W['sos_net'][:, :j + 1]).sum(1),
              'comebacks': (sw == 1).sum(1), 'past_churns': np.nan_to_num(W['churn'][:, :j + 1]).sum(1)},
        'D': {'active_months': on[:, win].sum(1), 'stops': (sw[:, max(0, j - 6):] == -1).sum(1), 'months_since_off': np.where(off.any(1), off.argmax(1), 99)}}

def at_risk(j):
    on, off = np.nan_to_num(W['on']), np.nan_to_num(W['off'])
    box = ~((off[:, j] == 1) & (off[:, j - 1] == 1))                                  # MAXBOX: not suspended/deactivated two months in a row
    return np.where(mob, on[:, j] == 1, box)

def z(v):
    s = pd.Series(v, dtype='float64'); g = s.groupby(mob)
    return ((s - g.transform('mean')) / g.transform('std').replace(0, np.nan)).fillna(0).clip(-4, 4).to_numpy()

def spearman(v, t):
    return pd.Series(v).rank().corr(pd.Series(t).rank()) if np.nanstd(v) > 0 else 0.0

# 1. learn signs and weights on Aug -> Sep, per product
aug, sep = indicators(7), indicators(8)
t_sep = np.nan_to_num(W['churn'][:, 8]); k_aug = at_risk(7)
R, PW = {}, {}
for m in (True, False):
    k = k_aug & (mob == m)
    for p, ind in aug.items():
        for n, v in ind.items(): R[(m, p, n)] = spearman(v[k], t_sep[k])
        pil = z(sum(R[(m, p, n)] * z(v) for n, v in ind.items()))
        PW[(m, p)] = spearman(pil[k], t_sep[k])
print('pillar correlation with churn, Aug -> Sep (mobile / MAXBOX):', {p: (round(PW[(True, p)], 3), round(PW[(False, p)], 3)) for p in aug})

# 2. apply to September
E = pd.DataFrame(index=f.index)
for p, ind in sep.items():
    for m in (True, False):
        val = z(sum(R[(m, p, n)] * z(v) for n, v in ind.items()))
        E.loc[mob == m, f'E_pillar_{p}'] = val[mob == m]
E['E_score'] = 0.0
for m in (True, False):
    wsum = sum(PW[(m, p)] ** 2 for p in sep)
    E.loc[mob == m, 'E_score'] = sum(PW[(m, p)] ** 2 / wsum * np.sign(PW[(m, p)]) * E.loc[mob == m, f'E_pillar_{p}'] for p in sep)
E['E_ladder_sep'], E['E_ladder_change'], E['E_suspended_used_months'] = sep['A']['ladder'], sep['A']['ladder_change'], sep['A']['suspended_used_months']
E = E.astype('float32')
print(f'pillars built in {time.time() - t0:.0f} s')

# 3. models, same hidden customers and splits as t1_ideas.py
ban = ['target', 'is_mobile', 'at_risk', 'M'] + [c for c in f if c.startswith(('id_', 'new_'))]
X = f.drop(columns=[c for c in ban if c in f]).copy()
for c in X.select_dtypes(exclude='number'): X[c] = X[c].astype('category').cat.codes.replace(-1, np.nan)
X = pd.concat([X.astype('float32'), E], axis=1).replace([np.inf, -np.inf], np.nan)
base = [c for c in X if c not in E]
CONF = {'v5 features': base, '+ T3 pillars': base + list(E)}
strat = f.is_mobile.astype(int).astype(str) + '_' + y.astype(str)
splits = [list(StratifiedKFold(3, shuffle=True, random_state=s).split(f, strat)) for s in (0, 1)]
P = {c: np.zeros((2, len(f))) for c in CONF}
risk = f.at_risk.to_numpy() == 1
for m in (1, 0):
    k = ((f.is_mobile == m).to_numpy()) & risk
    for label, cols in CONF.items():
        for s, folds in enumerate(splits):
            for tr, te in folds:
                a = np.intersect1d(tr, np.flatnonzero(k)); b = np.intersect1d(te, np.flatnonzero(k))
                for seed in (0, 1):
                    P[label][s, b] += lgb.LGBMClassifier(n_estimators=300, learning_rate=.03, num_leaves=15, min_child_samples=60, subsample=.8, subsample_freq=1,
                                                         colsample_bytree=.4, reg_lambda=10, n_jobs=8, random_state=seed, verbose=-1).fit(X.iloc[a][cols], y.iloc[a]).predict_proba(X.iloc[b][cols])[:, 1] / 2
        print(f'  {"mobile" if m else "MAXBOX"} {label} done ({time.time() - t0:.0f} s)', flush=True)

yv = y.to_numpy(); box = ~mob
def remap(order_score, p):
    """Keep the model's probabilities per product, but in the order of order_score (customers at risk only)."""
    out = p.copy()
    for m in (True, False):
        k = np.flatnonzero((mob == m) & risk); vals = np.sort(p[k]); r = pd.Series(order_score[k]).rank(method='first').to_numpy().astype(int) - 1
        out[k] = vals[r]
    return out
pb = P['v5 features'].mean(0)
score = np.where(risk, E['E_score'].to_numpy(dtype='float64'), -99)
rk = lambda v: pd.Series(v).groupby(mob).rank(pct=True).to_numpy()
V = {'v5 features': pb, '+ T3 pillars': P['+ T3 pillars'].mean(0), 'scorecard alone': np.where(risk, remap(score, pb), 0)}
for w in (.1, .2, .3): V[f'v5 + scorecard mixed {w:.0%}'] = np.where(risk, remap((1 - w) * rk(pb) + w * rk(score), pb), 0)
t = pd.DataFrame({l: {'all': AP(yv, p), 'mobile': AP(yv[mob], p[mob]), 'MAXBOX': AP(yv[box], p[box])} for l, p in V.items()}).T
t['gain'] = t['all'] - t.loc['v5 features', 'all']; print('\n', t.round(4).to_string())

rng = np.random.default_rng(0); draws = [rng.integers(0, len(f), len(f)) for _ in range(300)]
bb = np.array([AP(yv[d], pb[d]) for d in draws])
print('\nchange vs v5 features over 300 draws: mean, 90 % range, share of draws where it is better')
for label, p in list(V.items())[1:]:
    g = np.array([AP(yv[d], p[d]) for d in draws]) - bb
    print(f'  {label:30s} {g.mean():+.4f}  [{np.quantile(g, .05):+.4f}, {np.quantile(g, .95):+.4f}]  better in {(g > 0).mean():.0%}')
pd.to_pickle(E, 'tables/pillar_features.pkl'); print(f'\ndone in {time.time() - t0:.0f} s')
