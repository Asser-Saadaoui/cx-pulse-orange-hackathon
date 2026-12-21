"use client";

import { setWorkerUrl, type ExpressionSpecification, type StyleSpecification } from "maplibre-gl";
import { RotateCcwIcon } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import Map, { Layer, NavigationControl, Popup, Source, type MapLayerMouseEvent, type MapRef } from "react-map-gl/maplibre";

import type { LayerId, SitePoint, Zone } from "@/lib/api";
import { LAYER_SCALES, NE_COLOR, num, pct } from "@/lib/format";

// Bundlers break MapLibre's own worker URL; serve it from /public (copied by scripts/copy-maplibre-worker.mjs).
setWorkerUrl("/maplibre/maplibre-gl-worker.mjs");

type FC = GeoJSON.FeatureCollection<GeoJSON.Polygon | GeoJSON.MultiPolygon, Record<string, unknown>>;

const BASE_STYLE: StyleSpecification = {
  version: 8,
  // a globe for the opening shot, flat (mercator) from the country view on: zones and 3D blocks stay as designed
  projection: { type: ["interpolate", ["linear"], ["zoom"], 3, "vertical-perspective", 5, "mercator"] } as StyleSpecification["projection"],
  sources: {
    osm: {
      type: "raster",
      tiles: ["https://tile.openstreetmap.org/{z}/{x}/{y}.png"],
      tileSize: 256,
      maxzoom: 18,
      attribution: "© OpenStreetMap contributors · Limites © Map Tunisia (ODbL)",
    },
  },
  layers: [
    { id: "bg", type: "background", paint: { "background-color": "#eef0f2" } },
    // The world for the opening shot, then nothing at country level (no foreign-script labels on the national
    // view), then street context once zoomed into a region.
    {
      id: "osm",
      type: "raster",
      source: "osm",
      paint: {
        "raster-opacity": ["interpolate", ["linear"], ["zoom"], 3, 0.75, 4.8, 0, 7.5, 0, 8.5, 0.6],
        "raster-saturation": -0.9,
      },
    },
  ],
};

const TUNISIA_BOUNDS: [[number, number], [number, number]] = [
  [7.4, 30.2],
  [11.7, 37.6],
];

function colorExpr(layer: LayerId): ExpressionSpecification {
  // step, not interpolate: every zone gets exactly one of the legend's colours
  const [first, ...rest] = LAYER_SCALES[layer].stops;
  return [
    "case",
    ["==", ["typeof", ["get", "value"]], "number"],
    ["step", ["get", "value"], first[1], ...rest.flatMap(([t, c]) => [t, c])] as unknown as ExpressionSpecification,
    NE_COLOR,
  ] as ExpressionSpecification;
}

// 3D view of a selected gouvernorat: délégations rise by their legend class, taller = worse.
const MAX_HEIGHT = 14000; // metres at the top class; reads well at the tilt below
const TILT = { pitch: 50, bearing: -12 };
const RISE_MS = 1100;

/** Height by legend class; flattens as you zoom past the gouvernorat so a délégation view stays readable. k = rise. */
function heightExpr(layer: LayerId, k = 1): ExpressionSpecification {
  const { stops, higherIsWorse } = LAYER_SCALES[layer];
  const n = stops.length;
  const byClass = (scale: number) => {
    const h = (i: number) => Math.round(((higherIsWorse ? i + 1 : n - i) / n) * MAX_HEIGHT * scale);
    return [
      "case",
      ["==", ["typeof", ["get", "value"]], "number"],
      ["step", ["get", "value"], h(0), ...stops.slice(1).flatMap(([t], i) => [t, h(i + 1)])],
      Math.round(MAX_HEIGHT * 0.05 * scale), // not evaluated: a thin grey slab
    ];
  };
  return ["interpolate", ["linear"], ["zoom"], 9, byClass(k), 11, byClass(k * 0.04)] as unknown as ExpressionSpecification;
}

// opening shot: from the whole earth down to Tunisia, on every page load (F5 included); coming back to the map
// from another page of the app does not replay it (this flag lives as long as the loaded page)
let introPlayed = false;
const INTRO_MS = 4200;
const EARTH_VIEW = { longitude: 9.5, latitude: 22, zoom: 1.1 };

const reducedMotion = () => typeof window !== "undefined" && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

function bboxOf(f: GeoJSON.Feature<GeoJSON.Polygon | GeoJSON.MultiPolygon>): [[number, number], [number, number]] {
  let x0 = 180,
    y0 = 90,
    x1 = -180,
    y1 = -90;
  const polys = f.geometry.type === "Polygon" ? [f.geometry.coordinates] : f.geometry.coordinates;
  for (const poly of polys)
    for (const [x, y] of poly[0]) {
      x0 = Math.min(x0, x);
      y0 = Math.min(y0, y);
      x1 = Math.max(x1, x);
      y1 = Math.max(y1, y);
    }
  return [
    [x0, y0],
    [x1, y1],
  ];
}

function useGeo(path: string) {
  const [data, setData] = useState<FC | null>(null);
  useEffect(() => {
    let alive = true;
    fetch(path)
      .then((r) => r.json())
      .then((d) => alive && setData(d));
    return () => {
      alive = false;
    };
  }, [path]);
  return data;
}

export interface TunisiaMapProps {
  layer: LayerId;
  gov: string | null;
  deleg: string | null;
  site: string | null;
  govValues: Zone[];
  delegValues: Zone[];
  sites: SitePoint[];
  onSelectGov: (id: string) => void;
  onSelectDeleg: (id: string) => void;
  onSelectSite: (s: SitePoint) => void;
  /** Clear gov, délégation and site. */
  onReset: () => void;
}

export function TunisiaMap(p: TunisiaMapProps) {
  const ref = useRef<MapRef>(null);
  const [intro] = useState(() => typeof window !== "undefined" && !introPlayed && !reducedMotion());
  const introRun = useRef<{ until: number; key: string } | null>(null);
  const [loaded, setLoaded] = useState(false); // the opening shot waits for the map, or it would play unseen
  const countryGeo = useGeo("/geo/tunisia-country-medium.geojson");
  const govGeo = useGeo("/geo/tunisia-governorates-medium.geojson");
  const delGeo = useGeo("/geo/tunisia-delegations-medium.geojson");
  const [hover, setHover] = useState<{ lng: number; lat: number; title: string; value: string; sub?: string } | null>(
    null,
  );
  const scale = LAYER_SCALES[p.layer];

  const govFc = useMemo(() => {
    if (!govGeo) return null;
    const v = Object.fromEntries(p.govValues.map((z) => [z.id, z]));
    return {
      ...govGeo,
      features: govGeo.features.map((f) => {
        const z = v[f.properties.id as string];
        return { ...f, properties: { ...f.properties, ...(z?.value != null ? { value: z.value } : {}), n: z?.n_customers ?? 0 } };
      }),
    } as FC;
  }, [govGeo, p.govValues]);

  const delFc = useMemo(() => {
    if (!delGeo || !p.gov) return null;
    const v = Object.fromEntries(p.delegValues.map((z) => [z.id, z]));
    return {
      ...delGeo,
      features: delGeo.features
        .filter((f) => f.properties.governorate === p.gov)
        .map((f) => {
          const z = v[f.properties.id as string];
          return { ...f, properties: { ...f.properties, ...(z?.value != null ? { value: z.value } : {}), n: z?.n_customers ?? 0 } };
        }),
    } as FC;
  }, [delGeo, p.gov, p.delegValues]);

  const siteFc = useMemo(
    () =>
      ({
        type: "FeatureCollection",
        features: p.sites.map((s) => ({
          type: "Feature",
          geometry: { type: "Point", coordinates: [s.longitude, s.latitude] },
          properties: { ...s, ...(s.value != null ? { value: s.value } : { value: null }), selected: s.site === p.site },
        })),
      }) as GeoJSON.FeatureCollection,
    [p.sites, p.site],
  );

  // zoom on selection
  useEffect(() => {
    const map = ref.current;
    if (!map || (intro && !loaded)) return;
    if (p.site) {
      const s = p.sites.find((x) => x.site === p.site);
      const first = intro && !introRun.current;
      if (first && s) {
        introRun.current = { until: Date.now() + INTRO_MS, key: p.site };
        introPlayed = true;
      }
      if (s)
        map.flyTo({
          center: [s.longitude, s.latitude],
          zoom: Math.max(map.getZoom(), 10),
          duration: reducedMotion() ? 0 : first ? INTRO_MS : 900,
          essential: true,
        });
      return;
    }
    const target =
      (p.deleg && delGeo?.features.find((f) => f.properties.id === p.deleg)) ||
      (p.gov && govGeo?.features.find((f) => f.properties.id === p.gov));
    // first camera move of the session: the opening shot from the earth; later reruns for the same place
    // (geometry loading) must not cut it short
    const key = String(target ? target.properties.id : "country");
    const running = introRun.current;
    if (running && Date.now() < running.until && running.key === key) return;
    let duration = reducedMotion() ? 0 : 1400;
    if (intro && !running) {
      duration = INTRO_MS;
      introRun.current = { until: Date.now() + INTRO_MS, key };
      introPlayed = true;
    }
    // tilt into 3D on a gouvernorat, back to a flat map for the whole country
    map.fitBounds(target ? bboxOf(target) : TUNISIA_BOUNDS, {
      padding: 40,
      duration,
      ...(p.gov ? TILT : { pitch: 0, bearing: 0 }),
      essential: true,
    });
  }, [p.gov, p.deleg, p.site, govGeo, delGeo, p.sites, intro, loaded]);

  const hasDel = delFc != null;
  // site dots must stay on top: React may add their layer before the zones, so re-check whenever layers change
  useEffect(() => {
    const map = ref.current?.getMap();
    if (!map) return;
    const toTop = () => {
      const ids = map.getStyle()?.layers?.map((l) => l.id) ?? [];
      if (ids.includes("sites") && ids[ids.length - 1] !== "sites") map.moveLayer("sites");
    };
    toTop();
    map.on("styledata", toTop);
    return () => {
      map.off("styledata", toTop);
    };
  }, [p.gov, hasDel]);

  // délégations grow from the ground each time a gouvernorat opens
  useEffect(() => {
    const map = ref.current?.getMap();
    if (!map || !p.gov || !hasDel || !map.getLayer("deleg-fill")) return;
    const full = heightExpr(p.layer);
    if (reducedMotion()) return;
    map.setPaintProperty("deleg-fill", "fill-extrusion-height", heightExpr(p.layer, 0));
    let raf = 0;
    const t0 = performance.now();
    const step = (now: number) => {
      const t = Math.min(1, (now - t0) / RISE_MS);
      const k = 1 - Math.pow(1 - t, 3); // ease-out
      if (!map.getLayer("deleg-fill")) return;
      map.setPaintProperty("deleg-fill", "fill-extrusion-height", t < 1 ? heightExpr(p.layer, k) : full);
      if (t < 1) raf = requestAnimationFrame(step);
    };
    raf = requestAnimationFrame(step);
    return () => cancelAnimationFrame(raf);
    // replay only when the gouvernorat changes, not when its values refresh
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [p.gov, hasDel]);

  const onClick = (e: MapLayerMouseEvent) => {
    const f = e.features?.[0];
    if (!f) return;
    if (f.layer.id === "sites") {
      const s = p.sites.find((x) => x.site === f.properties.site);
      if (s) p.onSelectSite(s);
    } else if (f.layer.id === "deleg-fill") p.onSelectDeleg(f.properties.id as string);
    else if (f.layer.id === "gov-fill") p.onSelectGov(f.properties.id as string);
  };

  const onMove = (e: MapLayerMouseEvent) => {
    const f = e.features?.[0];
    if (!f) return setHover(null);
    const v = typeof f.properties.value === "number" ? f.properties.value : null;
    if (f.layer.id === "sites") {
      setHover({
        lng: e.lngLat.lng,
        lat: e.lngLat.lat,
        title: `${f.properties.site} · ${f.properties.deleg_name}`,
        value: scale.fmt(v),
        sub: `${f.properties.n_customers} clients · ${f.properties.technologies}`,
      });
    } else {
      setHover({
        lng: e.lngLat.lng,
        lat: e.lngLat.lat,
        title: String(f.properties.name_fr),
        value: scale.fmt(v),
        sub: `${f.properties.n ?? 0} clients`,
      });
    }
  };

  const interactive = ["gov-fill", ...(p.gov ? ["deleg-fill", "sites"] : [])];

  return (
    <div className="relative h-full min-h-[420px] w-full overflow-hidden rounded-xl border">
      <Map
        ref={ref}
        initialViewState={intro ? EARTH_VIEW : { bounds: TUNISIA_BOUNDS, fitBoundsOptions: { padding: 30 } }}
        mapStyle={BASE_STYLE}
        interactiveLayerIds={interactive}
        onClick={onClick}
        onMouseMove={onMove}
        onMouseLeave={() => setHover(null)}
        cursor={hover ? "pointer" : "grab"}
        style={{ width: "100%", height: "100%" }}
        attributionControl={{ compact: true }}
        onLoad={(e) => {
          setLoaded(true);
          // read-only handle for the browser tests and the demo autopilot (demo/autopilot.cjs), also in production
          (window as unknown as { __cxMap?: unknown }).__cxMap = e.target;
        }}
      >
        <NavigationControl position="bottom-right" visualizePitch />
        {countryGeo && (
          <Source id="country" type="geojson" data={countryGeo}>
            <Layer id="country-fill" type="fill" paint={{ "fill-color": "#ffffff" }} />
            <Layer id="country-line" type="line" paint={{ "line-color": "#a1a1aa", "line-width": 1 }} />
          </Source>
        )}
        {govFc && (
          <Source id="gov" type="geojson" data={govFc}>
            <Layer
              id="gov-fill"
              type="fill"
              paint={{
                "fill-color": colorExpr(p.layer),
                "fill-opacity": p.gov ? 0.18 : 0.78,
              }}
            />
            <Layer id="gov-line" type="line" paint={{ "line-color": "#ffffff", "line-width": p.gov ? 1 : 1.2 }} />
            <Layer
              id="gov-selected"
              type="line"
              filter={["==", ["get", "id"], p.gov ?? ""]}
              paint={{ "line-color": "#ff7900", "line-width": 2.5 }}
            />
          </Source>
        )}
        {delFc && (
          <Source id="deleg" type="geojson" data={delFc}>
            <Layer id="deleg-line" type="line" paint={{ "line-color": "#ffffff", "line-width": 1 }} />
            <Layer
              id="deleg-selected"
              type="line"
              filter={["==", ["get", "id"], p.deleg ?? ""]}
              paint={{ "line-color": "#ff7900", "line-width": 2.5 }}
            />
            <Layer
              id="deleg-fill"
              type="fill-extrusion"
              paint={{
                // the selected délégation turns orange, like selected sites and outlines
                "fill-extrusion-color": [
                  "case",
                  ["==", ["get", "id"], p.deleg ?? ""],
                  "#ff7900",
                  colorExpr(p.layer),
                ] as ExpressionSpecification,
                "fill-extrusion-height": heightExpr(p.layer),
                "fill-extrusion-base": 0,
                "fill-extrusion-opacity": p.site ? 0.35 : p.deleg ? 0.6 : 0.88,
                "fill-extrusion-vertical-gradient": true,
              }}
            />
          </Source>
        )}
        {p.gov && (
          <Source id="sites" type="geojson" data={siteFc}>
            <Layer
              id="sites"
              type="circle"
              paint={{
                "circle-radius": ["interpolate", ["linear"], ["zoom"], 6, 3, 9, 5, 12, 8],
                "circle-color": colorExpr(p.layer),
                "circle-stroke-color": ["case", ["get", "selected"], "#ff7900", "#3f3f46"],
                "circle-stroke-width": ["case", ["get", "selected"], 3, 0.8],
              }}
            />
          </Source>
        )}
        {hover && (
          <Popup longitude={hover.lng} latitude={hover.lat} closeButton={false} offset={12} maxWidth="260px">
            <div className="text-xs">
              <div className="font-semibold">{hover.title}</div>
              <div>
                {scale.short} : <span className="font-medium">{hover.value}</span>
              </div>
              {hover.sub && <div className="text-zinc-500">{hover.sub}</div>}
            </div>
          </Popup>
        )}
      </Map>
      <Legend layer={p.layer} />
      <button
        type="button"
        onClick={() => {
          p.onReset();
          // also undo a manual pan, zoom or tilt when nothing is selected
          ref.current?.fitBounds(TUNISIA_BOUNDS, { padding: 30, pitch: 0, bearing: 0, duration: reducedMotion() ? 0 : 1200, essential: true });
        }}
        title="Revenir à la carte de toute la Tunisie, à plat"
        className="bg-background/95 hover:bg-background text-foreground focus-visible:ring-ring/50 absolute top-3 right-3 flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-xs font-medium shadow-[0_2px_8px_-4px_rgb(0_0_0/0.2)] outline-none focus-visible:ring-2"
      >
        <RotateCcwIcon className="size-3.5" aria-hidden />
        Vue initiale
      </button>
    </div>
  );
}

function Legend({ layer }: { layer: LayerId }) {
  const s = LAYER_SCALES[layer];
  const tick = (v: number) =>
    layer === "qoe" || layer === "qos" || layer === "complaints" ? num(v, 0) : layer === "incidents" ? num(v, 1) : pct(v, 0);
  return (
    <div className="bg-background/95 absolute top-3 left-3 max-w-[calc(100%-1.5rem)] rounded-lg border px-2.5 py-2 text-[11px] shadow-[0_2px_8px_-4px_rgb(0_0_0/0.2)]">
      <div className="mb-1.5 font-medium">{s.label}</div>
      <div className="flex items-start gap-px">
        {s.stops.map(([t, c], i) => (
          <div key={t} className="flex w-12 flex-col gap-1">
            <span className={`h-2 ${i === 0 ? "rounded-l-sm" : ""} ${i === s.stops.length - 1 ? "rounded-r-sm" : ""}`} style={{ background: c }} />
            <span className="text-muted-foreground tabular-nums">
              {i === s.stops.length - 1 ? "≥ " : ""}
              {tick(t)}
            </span>
          </div>
        ))}
        <div className="ml-2 flex flex-col gap-1">
          <span className="h-2 w-6 rounded-sm" style={{ background: NE_COLOR }} />
          <span className="text-muted-foreground">n.é.</span>
        </div>
      </div>
    </div>
  );
}
