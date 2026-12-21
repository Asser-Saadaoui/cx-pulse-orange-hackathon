"""Generate SVG maps from the Map Tunisia GeoJSON (ODbL).

Outputs (in geo/svg/):
  tunisia-gouvernorats.svg              all 24 gouvernorats, one <path> each (id = TN-xx)
  tunisia-delegations.svg               all 279 délégations, one <path> each, grouped by gouvernorat
  gouvernorats/TN-xx_<name>.svg         one gouvernorat, its délégations as separate <path>s
  delegations/TN-xx/<ins>_<name>.svg    one délégation alone

Projection: Web Mercator (same as MapLibre), fitted to each file's bounding box.
Every <path> carries id, data-name, data-name-ar, data-gov, so the React app can style/click it.
Usage: python make_svgs.py [--geo-dir DIR] [--size 800]
"""
import argparse
import json
import math
import os
import re
import unicodedata
from html import escape

ATTRIB = "© Map Tunisia (ODbL 1.0), data4tunisia.org"


def slug(s):
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    return re.sub(r"[^A-Za-z0-9]+", "-", s).strip("-") or "x"


def merc(lon, lat):
    x = math.radians(lon)
    y = math.log(math.tan(math.pi / 4 + math.radians(lat) / 2))
    return x, -y  # SVG y grows downwards


def polys_of(geom):
    return geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]


def bbox(features):
    xs, ys = [], []
    for f in features:
        for poly in polys_of(f["geometry"]):
            for p in poly[0]:
                x, y = merc(*p[:2])
                xs.append(x)
                ys.append(y)
    return min(xs), min(ys), max(xs), max(ys)


class Fit:
    def __init__(self, box, size, pad=10):
        x0, y0, x1, y1 = box
        w, h = x1 - x0, y1 - y0
        self.k = (size - 2 * pad) / max(w, h)
        self.x0, self.y0, self.pad = x0, y0, pad
        self.w = round(w * self.k + 2 * pad, 1)
        self.h = round(h * self.k + 2 * pad, 1)

    def pt(self, lon, lat):
        x, y = merc(lon, lat)
        return (x - self.x0) * self.k + self.pad, (y - self.y0) * self.k + self.pad


def path_d(geom, fit):
    parts = []
    for poly in polys_of(geom):
        for ring in poly:
            pts = [fit.pt(*p[:2]) for p in ring]
            # drop points closer than 0.3 px to the previous one (keeps files small)
            out = [pts[0]]
            for p in pts[1:]:
                if abs(p[0] - out[-1][0]) + abs(p[1] - out[-1][1]) >= 0.3:
                    out.append(p)
            if len(out) < 3:
                continue
            parts.append("M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in out) + " Z")
    return " ".join(parts)


def path_el(f, fit, fill, gov=None):
    p = f["properties"]
    return (f'<path id="{escape(p["id"])}" data-name="{escape(p["name_fr"])}" '
            f'data-name-ar="{escape(p.get("name_ar", ""))}" data-gov="{escape(gov or p.get("governorate", p["id"]))}" '
            f'fill="{fill}" d="{path_d(f["geometry"], fit)}"><title>{escape(p["name_fr"])}</title></path>')


def svg_doc(fit, title, body):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {fit.w} {fit.h}" width="{fit.w}" height="{fit.h}">\n'
            f'<title>{escape(title)}</title>\n<desc>{ATTRIB}</desc>\n'
            '<style>path{stroke:#ffffff;stroke-width:0.8;stroke-linejoin:round}'
            '.outline{fill:none;stroke:#1e1e1e;stroke-width:1.4}path:hover{opacity:.8}</style>\n'
            f'{body}\n</svg>\n')


PALETTE = ["#e7f5ff", "#d0ebff", "#a5d8ff", "#74c0fc", "#c5f6fa", "#99e9f2", "#d3f9d8", "#b2f2bb"]


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--geo-dir", default=here)
    ap.add_argument("--size", type=int, default=800)
    a = ap.parse_args()
    out = os.path.join(a.geo_dir, "svg")

    govs = json.load(open(os.path.join(a.geo_dir, "tunisia-governorates-medium.geojson"), encoding="utf-8"))["features"]
    dels = json.load(open(os.path.join(a.geo_dir, "tunisia-delegations-medium.geojson"), encoding="utf-8"))["features"]
    gov_name = {g["properties"]["id"]: g["properties"]["name_fr"] for g in govs}
    os.makedirs(os.path.join(out, "gouvernorats"), exist_ok=True)

    # national maps
    fit = Fit(bbox(govs), a.size)
    body = "\n".join(path_el(g, fit, PALETTE[i % len(PALETTE)]) for i, g in enumerate(govs))
    open(os.path.join(out, "tunisia-gouvernorats.svg"), "w", encoding="utf-8").write(
        svg_doc(fit, "Tunisie : gouvernorats", body))

    groups = []
    for i, g in enumerate(govs):
        gid = g["properties"]["id"]
        paths = [path_el(d, fit, PALETTE[i % len(PALETTE)]) for d in dels if d["properties"]["governorate"] == gid]
        groups.append(f'<g id="g-{gid}" data-name="{escape(gov_name[gid])}">\n' + "\n".join(paths) + "\n</g>")
    open(os.path.join(out, "tunisia-delegations.svg"), "w", encoding="utf-8").write(
        svg_doc(fit, "Tunisie : délégations", "\n".join(groups)))

    n_gov = n_del = 0
    for i, g in enumerate(govs):
        gid = g["properties"]["id"]
        mine = [d for d in dels if d["properties"]["governorate"] == gid]
        # one gouvernorat with its délégations
        fit = Fit(bbox([g]), a.size)
        body = "\n".join(path_el(d, fit, PALETTE[j % len(PALETTE)]) for j, d in enumerate(mine))
        body += f'\n<path class="outline" d="{path_d(g["geometry"], fit)}"/>'
        name = f'{gid}_{slug(gov_name[gid])}.svg'
        open(os.path.join(out, "gouvernorats", name), "w", encoding="utf-8").write(
            svg_doc(fit, f"{gov_name[gid]} : délégations", body))
        n_gov += 1
        # each délégation alone
        ddir = os.path.join(out, "delegations", f'{gid}_{slug(gov_name[gid])}')
        os.makedirs(ddir, exist_ok=True)
        for d in mine:
            p = d["properties"]
            fit = Fit(bbox([d]), a.size // 2)
            fname = f'{p["ins_code"]}_{slug(p["name_fr"])}.svg'
            open(os.path.join(ddir, fname), "w", encoding="utf-8").write(
                svg_doc(fit, f'{p["name_fr"]} ({gov_name[gid]})', path_el(d, fit, "#a5d8ff")))
            n_del += 1
    print(f"wrote 2 national maps, {n_gov} gouvernorat maps, {n_del} délégation maps in {out}")


if __name__ == "__main__":
    main()
