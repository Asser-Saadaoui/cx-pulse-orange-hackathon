import type { LayerId } from "./api";

const nf = new Intl.NumberFormat("fr-FR");

export const num = (x: number | null | undefined, digits = 0) =>
  x === null || x === undefined || Number.isNaN(x)
    ? "n.é."
    : new Intl.NumberFormat("fr-FR", { maximumFractionDigits: digits, minimumFractionDigits: digits }).format(x);

export const int = (x: number | null | undefined) => (x === null || x === undefined ? "n.é." : nf.format(x));

export const pct = (x: number | null | undefined, digits = 1) =>
  x === null || x === undefined || Number.isNaN(x) ? "n.é." : `${num(100 * x, digits)} %`;

/** One sentence for a repair simulation; says so when the churn effect is not estimated. */
export function simSentence(s: {
  qoe_before: number;
  qoe_after: number;
  at_risk_before: number;
  at_risk_after: number | null;
  churners_avoided: number | null;
  churners_avoided_low?: number;
  churners_avoided_high?: number;
}) {
  const qoe = `QoE ${num(s.qoe_before, 0)} → ${num(s.qoe_after, 0)}`;
  if (s.churners_avoided == null) return `${qoe} ; effet sur le churn non estimé (historique apparié absent).`;
  const ci = s.churners_avoided_low != null ? ` (IC 95 % ${num(s.churners_avoided_low, 1)}–${num(s.churners_avoided_high, 1)})` : "";
  return `${qoe}, clients à risque ${s.at_risk_before} → ${s.at_risk_after}, ≈${num(s.churners_avoided, 1)} départ(s) évité(s)${ci}.`;
}

/** Map/legend colour scales. `higherIsWorse` decides the direction. */
export const LAYER_SCALES: Record<
  LayerId,
  { label: string; short: string; stops: [number, string][]; fmt: (v: number | null) => string; higherIsWorse: boolean }
> = {
  churn: {
    label: "Part de clients à risque de churn (top 5 % national)",
    short: "Risque de churn (T1)",
    stops: [
      [0.0, "#fff7bc"],
      [0.03, "#fec44f"],
      [0.06, "#fe9929"],
      [0.1, "#e6550d"],
      [0.16, "#a63603"],
    ],
    fmt: (v) => pct(v),
    higherIsWorse: true,
  },
  qoe: {
    label: "Score QoE moyen (/100)",
    short: "Score QoE (T3)",
    stops: [
      [40, "#a50f15"],
      [55, "#ef3b2c"],
      [65, "#fc9272"],
      [75, "#a1d99b"],
      [85, "#31a354"],
    ],
    fmt: (v) => (v === null ? "n.é." : `${num(v, 1)}/100`),
    higherIsWorse: false,
  },
  typology: {
    label: "Contacts techniques pour 1 000 clients (90 j)",
    short: "Contacts techniques (T2)",
    stops: [
      [150, "#f2f0f7"],
      [225, "#cbc9e2"],
      [300, "#9e9ac8"],
      [400, "#756bb1"],
      [550, "#54278f"],
    ],
    fmt: (v) => num(v, 0),
    higherIsWorse: true,
  },
  incidents: {
    label: "Incidents par site (30 j)",
    short: "Incidents",
    stops: [
      [0, "#f7fbff"],
      [1, "#c6dbef"],
      [2, "#6baed6"],
      [3.5, "#2171b5"],
      [5, "#08306b"],
    ],
    fmt: (v) => num(v, 1),
    higherIsWorse: true,
  },
  degradation: {
    label: "Heures chargées dégradées",
    short: "Dégradation radio",
    stops: [
      [0.05, "#ffffcc"],
      [0.15, "#ffeda0"],
      [0.25, "#feb24c"],
      [0.4, "#f03b20"],
      [0.55, "#bd0026"],
    ],
    fmt: (v) => pct(v),
    higherIsWorse: true,
  },
  global: {
    label: "Part de clients sous 65 (score global)",
    short: "Score global",
    // the cahier des charges legend: < 10 % · 10–20 % · 20–35 % · ≥ 35 %
    stops: [
      [0, "#1a9850"],
      [0.1, "#fee08b"],
      [0.2, "#fc8d59"],
      [0.35, "#d73027"],
    ],
    fmt: (v) => pct(v),
    higherIsWorse: true,
  },
  qos: {
    label: "Score réseau des sites (QoS /100)",
    short: "Score réseau",
    stops: [
      [40, "#a50f15"],
      [55, "#ef3b2c"],
      [65, "#fc9272"],
      [75, "#a1d99b"],
      [85, "#31a354"],
    ],
    fmt: (v) => (v === null ? "n.é." : `${num(v, 1)}/100`),
    higherIsWorse: false,
  },
  complaints: {
    label: "Réclamations pour 1 000 clients (depuis janvier)",
    short: "Réclamations",
    stops: [
      [0, "#f7f4f9"],
      [200, "#d4b9da"],
      [350, "#c994c7"],
      [500, "#dd3497"],
      [700, "#91003f"],
    ],
    fmt: (v) => num(v, 0),
    higherIsWorse: true,
  },
  tech: {
    label: "Part de sites avec la 5G",
    short: "Technologies (5G)",
    stops: [
      [0, "#f1eef6"],
      [0.2, "#bdc9e1"],
      [0.35, "#74a9cf"],
      [0.5, "#2b8cbe"],
      [0.65, "#045a8d"],
    ],
    fmt: (v) => pct(v, 0),
    higherIsWorse: false,
  },
};

/** Layers grouped for the layer menu. */
export const LAYER_GROUPS: { label: string; layers: LayerId[] }[] = [
  { label: "Clients", layers: ["churn", "global", "qoe", "typology", "complaints"] },
  { label: "Réseau", layers: ["qos", "degradation", "incidents", "tech"] },
];

export const NE_COLOR = "#d4d4d8";

export function colorFor(layer: LayerId, v: number | null | undefined) {
  if (v === null || v === undefined || Number.isNaN(v)) return NE_COLOR;
  const stops = LAYER_SCALES[layer].stops;
  let c = stops[0][1];
  for (const [t, col] of stops) if (v >= t) c = col;
  return c;
}

/** Background + text for a QoE grade chip; every pair ≥ 4.5:1. */
export function gradeColor(grade: string) {
  return (
    {
      "Très bonne": "bg-emerald-700 text-white",
      Satisfaisante: "bg-emerald-100 text-emerald-900",
      Dégradée: "bg-amber-200 text-amber-950",
      "Fortement dégradée": "bg-orange-700 text-white",
      Critique: "bg-red-700 text-white",
    }[grade] ?? "bg-zinc-200 text-zinc-800"
  );
}

export function riskTone(p: number) {
  return p >= 0.1 ? "text-risk-high" : p >= 0.05 ? "text-risk-mid" : "text-risk-low";
}
