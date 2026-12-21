import duckdb
from pathlib import Path
OUT = Path.home() / "cx-pulse/t3/out"
con = duckdb.connect()
n = lambda c: f"coalesce(TRY_CAST({c} AS DOUBLE), 0)"
con.sql(f"""CREATE TABLE m AS SELECT msisdn, month, product, lower(contract_status) || CAST({n('flag_30')} AS INT) AS st,
  CASE WHEN product='mobile' THEN {n('churn_mobile')} ELSE {n('churn_max')} END AS ch FROM '{OUT}/bss_t3.parquet'""")
print(con.sql("SELECT product, month, count(*) n, avg(ch) rate FROM m GROUP BY ALL ORDER BY 1,2"))
print(con.sql("""SELECT a.product, b.st AS st_this, a.st AS st_prev, count(*) n, avg(b.ch) churn_rate
  FROM m a JOIN m b ON a.msisdn=b.msisdn AND a.month='202609' AND b.month='202610' GROUP BY ALL HAVING count(*)>300 ORDER BY 1,4 DESC"""))
