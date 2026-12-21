# Average of v6 and v7 (same test customers, same order) -> ~/submission_t1_v67.csv
import pandas as pd
from pathlib import Path
home = Path.home()
s6 = pd.read_csv(home / 'submission_t1_v6.csv', dtype={'msisdn': str}).set_index('msisdn').score
s7 = pd.read_csv(home / 'submission_t1_v7.csv', dtype={'msisdn': str}).set_index('msisdn').score.reindex(s6.index)
assert s7.notna().all() and len(s6) == 47_750
(0.5 * s6 + 0.5 * s7).rename('score').reset_index().to_csv(home / 'submission_t1_v67.csv', index=False)
print('submission_t1_v67.csv written')
