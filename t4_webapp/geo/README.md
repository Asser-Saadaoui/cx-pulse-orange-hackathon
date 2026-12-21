# Tunisia boundaries (public, not competition data)

Source: **Map Tunisia**, "Découpage administratif de la Tunisie : gouvernorats, délégations et imadas" on data4tunisia
<https://www.data4tunisia.org/datasets/decoupage-administratif-de-la-tunisie-gouvernorats-delegations-et-imadas-map-tunisia>
(upstream repo: <https://github.com/Alaa-Taieb/map-tunisia>, commit `4f59a15`). Downloaded 2026-12-13.

**License: ODbL 1.0.** Show the attribution "© Map Tunisia (ODbL)" on the map, and list it in the README Disclosures.

| File | Features | Key | Use in the app |
|---|---|---|---|
| `tunisia-country-medium.geojson` | 1 | `TN` | country outline / mask |
| `tunisia-regions-medium.geojson` + `regions.csv` | 7 | `centre-est`… | optional region level (Grand Tunis, Nord-Est…) |
| `tunisia-governorates-medium.geojson` + `governorates.csv` | 24 | `TN-11`… (ISO 3166-2), `ins_code` | **choropleth level 1** |
| `tunisia-delegations-medium.geojson` + `delegations.csv` | 279 | `delegation-1151`, `governorate` = `TN-xx` | **choropleth level 2** |

Attributes include `name_fr`, `name_en`, `name_ar`, `population_2014/2024`, `area_km2`, label points (`label_lon`, `label_lat`).
Population lets us show rates per 1 000 inhabitants or customers per inhabitant.
Not downloaded: imadas/sectors (2.8 MB, too fine) and the "full detail" versions.

## `assign_sites.py`
Puts each Orange site (lat/lon from `inventaire_sites.csv`) into its délégation and governorate, and checks the Orange
`gouvernorat` name against the polygon (names are normalised: accents, `Le`/`La` dropped, so `LE KEF` = `Le Kef`).
**Run it on EC2 only** (the inventory is competition data):

```bash
~/.venvs/odc-hackathon/bin/python geo/assign_sites.py <inventaire_sites.csv on EC2 disk> ~/cx-data/outputs/site_geo.csv
```
Output column `gov_match`: `ok`, `mismatch`, `polygon_only`, `name_only`, `outside`. Site coordinates are rounded to ~1 km,
so sites near a border can land in the neighbour délégation: trust the polygon for the map, report mismatches.
Tested here on the 279 délégation label points (279/279 correct) plus a sea point (`outside`) and a wrong name (`mismatch`).

## Putting it on EC2
These files are public, so copying them up is fine: `scp -r geo odc-hackathon:~/cx-pulse/` (≈1.6 MB),
then move the GeoJSON into `web/public/geo/`. Or download them again on EC2 with the same URLs.

## SVG maps (`make_svgs.py` → `svg/`)
`python3 make_svgs.py [--size 800]` regenerates them (Web Mercator, like MapLibre). 305 files, 2.8 MB:

| Path | What |
|---|---|
| `svg/tunisia-gouvernorats.svg` | 24 gouvernorats, one `<path id="TN-xx">` each |
| `svg/tunisia-delegations.svg` | 279 délégations in `<g id="g-TN-xx">` groups |
| `svg/gouvernorats/TN-xx_<Name>.svg` | one gouvernorat, its délégations as separate paths + black outline |
| `svg/delegations/TN-xx_<Name>/<ins_code>_<Name>.svg` | one délégation alone |

Every path has `id`, `data-name`, `data-name-ar`, `data-gov` and a `<title>` (hover tooltip), so React can colour it
(`fill`) and handle clicks by id. Attribution is in each file's `<desc>`. Checked: all 305 parse as XML; previews of
the national maps, Kasserine, Tunis, Sbeitla and Djerba rendered in headless Chrome look correct.
