"""Match Orange site coordinates and governorate names to the Map Tunisia boundaries.

Usage (on EC2, reading the inventory from S3 or a local copy on the EC2 disk):
    python assign_sites.py SITES_CSV OUT_CSV [--geo-dir DIR]

SITES_CSV needs the columns: site_code (or site), latitude, longitude, and optionally gouvernorat.
OUT_CSV gets: site, latitude, longitude, gouvernorat_src, gov_id, gov_name, deleg_id, deleg_name, gov_match
  gov_match = "ok" (name and polygon agree), "polygon_only", "name_only", "mismatch" or "outside".

No third-party packages: plain point-in-polygon (ray casting) with a bounding-box prefilter.
"""
import argparse
import csv
import json
import os
import sys
import unicodedata


def norm(name):
    """'Le Kef' -> 'KEF', 'La Manouba' -> 'MANOUBA', 'Kébili' -> 'KEBILI'."""
    if not name:
        return ""
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode()
    s = s.upper().replace("-", " ").replace("_", " ").replace("'", " ")
    words = [w for w in s.split() if w not in {"LE", "LA", "EL", "GOUVERNORAT", "DE"}]
    return " ".join(words)


def load_polygons(path, id_key, name_key):
    feats = []
    for f in json.load(open(path, encoding="utf-8"))["features"]:
        g = f["geometry"]
        polys = g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]
        xs = [p[0] for poly in polys for ring in poly for p in ring]
        ys = [p[1] for poly in polys for ring in poly for p in ring]
        feats.append({
            "id": f["properties"][id_key],
            "name": f["properties"][name_key],
            "gov": f["properties"].get("governorate", f["properties"][id_key]),
            "polys": polys,
            "bbox": (min(xs), min(ys), max(xs), max(ys)),
        })
    return feats


def in_ring(x, y, ring):
    inside = False
    j = len(ring) - 1
    for i in range(len(ring)):
        xi, yi = ring[i][0], ring[i][1]
        xj, yj = ring[j][0], ring[j][1]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi) + xi:
            inside = not inside
        j = i
    return inside


def in_feature(x, y, feat):
    x0, y0, x1, y1 = feat["bbox"]
    if not (x0 <= x <= x1 and y0 <= y <= y1):
        return False
    for poly in feat["polys"]:
        if in_ring(x, y, poly[0]) and not any(in_ring(x, y, hole) for hole in poly[1:]):
            return True
    return False


def locate(x, y, feats):
    for f in feats:
        if in_feature(x, y, f):
            return f
    return None


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("sites_csv")
    ap.add_argument("out_csv")
    ap.add_argument("--geo-dir", default=here)
    a = ap.parse_args()

    govs = load_polygons(os.path.join(a.geo_dir, "tunisia-governorates-medium.geojson"), "id", "name_fr")
    delegs = load_polygons(os.path.join(a.geo_dir, "tunisia-delegations-medium.geojson"), "id", "name_fr")
    gov_by_norm = {}
    for g in govs:
        gov_by_norm[norm(g["name"])] = g
    for r in csv.DictReader(open(os.path.join(a.geo_dir, "governorates.csv"), encoding="utf-8")):
        g = next(x for x in govs if x["id"] == r["id"])
        gov_by_norm.setdefault(norm(r["name_en"]), g)
    gov_by_id = {g["id"]: g for g in govs}

    counts = {}
    with open(a.sites_csv, encoding="utf-8-sig") as fin, open(a.out_csv, "w", newline="", encoding="utf-8") as fout:
        rd = csv.DictReader(fin)
        wr = csv.writer(fout)
        wr.writerow(["site", "latitude", "longitude", "gouvernorat_src", "gov_id", "gov_name",
                     "deleg_id", "deleg_name", "gov_match"])
        for row in rd:
            site = row.get("site_code") or row.get("site")
            src = row.get("gouvernorat", "")
            try:
                lat, lon = float(row["latitude"]), float(row["longitude"])
            except (KeyError, ValueError):
                lat = lon = None
            d = locate(lon, lat, delegs) if lat is not None else None
            g_poly = gov_by_id.get(d["gov"]) if d else (locate(lon, lat, govs) if lat is not None else None)
            g_name = gov_by_norm.get(norm(src))
            if g_poly and g_name:
                status = "ok" if g_poly["id"] == g_name["id"] else "mismatch"
            elif g_poly:
                status = "polygon_only"
            elif g_name:
                status = "name_only"
            else:
                status = "outside"
            g = g_poly or g_name
            counts[status] = counts.get(status, 0) + 1
            wr.writerow([site, lat, lon, src, g["id"] if g else "", g["name"] if g else "",
                         d["id"] if d else "", d["name"] if d else "", status])
    print("rows by match status:", counts, file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
