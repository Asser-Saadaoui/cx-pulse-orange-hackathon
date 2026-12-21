# Runs the v5 notebook code up to the training table, and saves it for the feature lab, Optuna and the vote. Prints counts only
import re, time, matplotlib; matplotlib.use('Agg'); import pandas as pd
t0 = time.time(); g = {}
src = open('T1_v5.py').read()
for cell in [b.partition('\n')[2] for b in re.split(r'^# %%', src, flags=re.M)[1:] if 'markdown' not in b.partition('\n')[0]]:
    exec(cell, g)
    if 'X_test = features(LAST)' in cell: break
data, X_test = g['data'], g['X_test']
meta = {'BASE': g['BASE'], 'IDS': g['IDS'], 'SHOP': g['SHOP'], 'GROUP': g['GROUP'], 'CYCLE': g['CYCLE'], 'FEATURES': g['FEATURES'], 'LAST': g['LAST'], 'FIRST': g['TRAIN_MONTHS'][0]}
data.to_pickle('tables/train_table.pkl'); X_test.to_pickle('tables/test_table.pkl'); pd.to_pickle(meta, 'tables/table_meta.pkl')
print(f'saved: train {data.shape}, test {X_test.shape}, mobile columns {len(meta["BASE"][1])}, MAXBOX columns {len(meta["BASE"][0])} ({time.time() - t0:.0f} s)')
