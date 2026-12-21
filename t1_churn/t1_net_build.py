# Site x month network table (2G/3G/4G/5G daily KPIs, up to 30 September) + site inventory. Prints counts only
import time, numpy as np, pandas as pd, duckdb
from pathlib import Path
t0 = time.time(); RAW = Path.home() / 'data/raw'; OUT = Path.home() / 'claude_t1/tables'
con = duckdb.connect(); con.sql("SET threads=3; SET memory_limit='6GB'; SET preserve_insertion_order=false")
src = lambda f: f"read_csv_auto('{RAW / 'kpi_radio' / f}')"
M = "year(date)*100 + month(date)"
q2 = f"""select substr(cast(site as varchar),1,8) s, {M} m, count(distinct date) ndays,
  sum(speech_traffic_erl) g2_erl, sum(edge_dl_volume_gb) g2_data, avg(cssr_speech_pct) g2_cssr, avg(cssr_data_pct) g2_cssr_data,
  avg(drop_rate_speech_pct) g2_drop, avg(tch_blocking_pct) g2_block, avg(lost_connection_data_pct) g2_lost, avg(ho_sr_pct) g2_ho
  from {src('kpi_radio_2g_daily.csv')} where date <= '2026-09-30' group by 1, 2"""
q3 = f"""select substr(cast(nodeb as varchar),1,8) s, {M} m, count(distinct date) ndays,
  sum(speech_traffic_erl) g3_erl, sum(data_volume_dlul) g3_data, avg(hsdpa_user_thr_kbps) g3_thr, avg(radio_congestion_pct) g3_cong,
  avg(ce_congestion_pct) g3_ce_cong, avg(avg_hsdpa_users) g3_users
  from {src('kpi_radio_3g_daily.csv')} where date <= '2026-09-30' group by 1, 2"""
q4 = lambda f, p: f"""select substr(cast(cell as varchar),1,8) s, {M} m, count(distinct date) ndays, sum(dl_volume_gb) {p}_data
  from {src(f)} where date <= '2026-09-30' group by 1, 2"""
parts = []
for name, q in (('2g', q2), ('3g', q3), ('4g', q4('kpi_radio_4g_daily.csv', 'g4')), ('5g', q4('kpi_radio_5g_daily.csv', 'g5'))):
    d = con.sql(q).df().set_index(['s', 'm']); days = d.pop("ndays")
    for c in d:
        if c.endswith(('_erl', '_data')): d[c] = d[c] / days                     # per day: February starts on the 14th
    parts.append(d); print(f'{name}: {len(d):,} site-months ({time.time() - t0:.0f} s)', flush=True)
net = pd.concat(parts, axis=1)
data = net[['g2_data', 'g3_data', 'g4_data', 'g5_data']].fillna(0)
net['data_23_share'] = (data.g2_data + data.g3_data) / data.sum(axis=1).replace(0, np.nan)
net['voice_2g_share'] = net.g2_erl / (net.g2_erl.fillna(0) + net.g3_erl.fillna(0)).replace(0, np.nan)
net.to_pickle(OUT / 'net_site_month.pkl'); print('months', sorted(net.index.get_level_values('m').unique()))

# inventory: one row per site
inv = pd.read_csv(RAW / 'inventaire/inventaire_sites.csv'); inv['s'] = inv.site_code.astype(str).str[:8]
cells = pd.read_csv(RAW / 'inventaire/inventaire_cellules.csv', usecols=['techno', 'site_code', 'active'])
cells['s'] = cells.site_code.astype(str).str[:8]
off4 = cells[cells.techno == '4G'].groupby('s').active.apply(lambda a: 1 - a.mean())
S = inv.drop_duplicates('s').set_index('s')
site = pd.DataFrame(index=S.index)
for t in ('2g', '3g', '4g', '5g'): site[f'inv_cells_{t}'] = S[f'cellules_{t}']
site['inv_technos'] = S.technos.astype(str).str.count('G'); site['inv_has_4g'] = (S.cellules_4g > 0).astype(int); site['inv_has_5g'] = (S.cellules_5g > 0).astype(int)
site['inv_4g_off_share'] = off4.reindex(site.index)
lat, lon = np.radians(S.latitude.to_numpy(float)), np.radians(S.longitude.to_numpy(float))
ok = np.isfinite(lat) & np.isfinite(lon)
dlat = lat[:, None] - lat[None, :]; dlon = lon[:, None] - lon[None, :]
km = 2 * 6371 * np.arcsin(np.sqrt(np.sin(dlat / 2) ** 2 + np.cos(lat[:, None]) * np.cos(lat[None, :]) * np.sin(dlon / 2) ** 2))
km[~ok, :] = np.nan; km[:, ~ok] = np.nan; np.fill_diagonal(km, np.inf)
site['inv_sites_1500m'] = (km < 1.5).sum(1); site['inv_sites_5km'] = (km < 5).sum(1)
has4, has5 = site.inv_has_4g.to_numpy() == 1, site.inv_has_5g.to_numpy() == 1
site['inv_km_nearest'] = np.nanmin(km, 1)
site['inv_km_nearest_4g'] = np.nanmin(np.where(has4[None, :], km, np.inf), 1); site['inv_km_nearest_5g'] = np.nanmin(np.where(has5[None, :], km, np.inf), 1)
site.loc[~ok, [c for c in site if c.startswith('inv_km') or c.startswith('inv_sites')]] = np.nan
site.replace(np.inf, np.nan).to_pickle(OUT / 'net_site_inventory.pkl')
print(f'inventory: {len(site):,} sites, {int((site.inv_has_4g == 0).sum())} without 4G, {int((site.inv_has_5g == 1).sum())} with 5G ({time.time() - t0:.0f} s)')
