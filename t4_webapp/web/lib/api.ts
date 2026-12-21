"use client";

import { useQuery } from "@tanstack/react-query";

export type Product = "all" | "mobile" | "maxbox";
export type LayerId = "churn" | "qoe" | "typology" | "incidents" | "degradation" | "global" | "qos" | "complaints" | "tech";

export interface Stats {
  n_customers: number;
  n_high_churn: number;
  share_high_churn: number | null;
  mean_qoe: number | null;
  share_low_qoe: number | null;
  share_ret: number | null;
  tech_per_1000?: number | null;
  expected_churners?: number;
  value_at_risk?: number;
  mean_churn?: number | null;
  mean_global?: number | null;
  share_global_low?: number | null;
  mean_qos?: number | null;
  mean_behaviour?: number | null;
  complaints_per_1000?: number | null;
  prev?: { mean_qoe: number | null; share_high_churn: number | null; share_global_low: number | null };
}

/** Repair simulation (M9): no churn figure when the matched history is missing. */
export type Sim = {
  n_customers: number;
  qoe_before: number;
  qoe_after: number;
  at_risk_before: number;
  at_risk_after: number | null;
  churners_avoided: number | null;
  churners_avoided_low?: number;
  churners_avoided_high?: number;
  method: string;
};

export interface Kpis extends Stats {
  n_contacts_90d: number;
  n_sites: number;
  n_sites_degraded: number;
  incidents_30d: number;
}

export interface Zone extends Stats {
  id: string;
  name: string;
  value: number | null;
  n_sites: number;
  incidents_per_site: number | null;
  degradation: number | null;
}

export interface ZonesResp {
  layer: LayerId;
  label: string;
  unit: string;
  zones: Zone[];
}

export interface SitePoint {
  site: string;
  latitude: number;
  longitude: number;
  gov_id: string;
  deleg_id: string;
  deleg_name: string;
  technologies: string;
  n_customers: number;
  incidents_30d: number;
  degradation_rate: number;
  priority: number;
  value: number | null;
}

export interface CustomerRow {
  msisdn: string;
  product: string;
  offer_name: string;
  segment: string;
  gouvernorat: string;
  site: string;
  churn_score: number;
  qoe_score: number | null;
  value_pct: number;
  next_typology: string;
  next_typology_label: string;
  priority: number;
  action: string;
  rank?: number;
}

export interface Typo {
  code: string;
  label: string;
  share: number;
}

export interface ZoneDetail {
  degraded_kpis?: { label: string; n_sites: number }[];
  recurrence_weeks?: number | null;
  n_sites_recurrent?: number | null;
  period?: string | null;
  sources?: string[];
  id: string;
  level: "gov" | "deleg";
  name: string;
  stats: Stats;
  national: Stats;
  n_sites: number;
  incidents_30d: number;
  degradation: number | null;
  top_rca: string | null;
  top_typologies: Typo[];
  worst_sites: {
    site: string;
    deleg_name: string;
    n_high_churn: number;
    degradation_rate: number;
    incidents_30d: number;
    top_rca: string;
    priority: number;
  }[];
  at_risk: CustomerRow[];
}

export interface SiteDetail {
  degraded_kpis?: { kpi: string; label: string; unit: string; value: number; status: string }[];
  recurrence_weeks?: number | null;
  period?: string | null;
  sources?: string[];
  site: string;
  latitude: number;
  longitude: number;
  gov_id: string;
  gov_name: string;
  deleg_id: string;
  deleg_name: string;
  technologies: string;
  n_cells: number;
  degradation_rate: number;
  incidents_30d: number;
  incident_minutes_30d: number;
  top_rca: string;
  site_down_hours: number;
  priority: number;
  rank_in_gov: number;
  n_sites_in_gov: number;
  stats: Stats;
  top_typologies: Typo[];
  at_risk: CustomerRow[];
}

export interface QoeComponent {
  component: string;
  label: string;
  raw_value: number;
  unit: string;
  subscore: number;
  weight: number;
  contribution: number;
  loss: number;
}

export interface CustomerDetail extends CustomerRow {
  score_behaviour?: number | null;
  score_qos?: number | null;
  score_global?: number | null;
  score_global_prev?: number | null;
  qoe_voice?: number | null;
  qoe_web?: number | null;
  qoe_video?: number | null;
  type_offre: string;
  prgname: string;
  life_time: number;
  deleg_name: string;
  gov_id: string;
  churn_rank_top_pct: number;
  churn_top_reasons: { feature: string; value: string; effect: number }[];
  next_typology_proba: number;
  next_typology_top3: { code: string; label: string; proba: number }[];
  qoe_components: QoeComponent[];
  grade: string;
  n_contacts_90d: number;
  last_typology: string | null;
  n_incidents_site_30d: number;
  site_info: {
    site: string;
    latitude: number;
    longitude: number;
    deleg_name: string;
    gov_name: string;
    technologies: string;
    degradation_rate: number;
    incidents_30d: number;
    incident_minutes_30d: number;
    top_rca: string;
  } | null;
}

export interface Meta {
  layers: { id: LayerId; label: string; unit: string }[];
  segments: string[];
  gouvernorats: { id: string; name: string }[];
  mock: boolean;
  updated: string | null;
  offers: string[];
  allow_download: boolean;
}

export interface SearchHit {
  type: "gouvernorat" | "delegation" | "site" | "client";
  id: string;
  label: string;
  gov?: string;
  deleg?: string;
}

function qs(params: Record<string, string | number | null | undefined>) {
  const p = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) {
    if (v !== null && v !== undefined && v !== "" && v !== "all") p.set(k, String(v));
  }
  const s = p.toString();
  return s ? `?${s}` : "";
}

export async function apiGet<T>(path: string, params: Record<string, string | number | null | undefined> = {}): Promise<T> {
  const r = await fetch(`/api${path}${qs(params)}`);
  if (!r.ok) throw new Error(`${r.status} ${await r.text()}`);
  return r.json();
}

export async function apiPost<T>(path: string, body: unknown): Promise<T> {
  const r = await fetch(`/api${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!r.ok) throw new Error(`${r.status} ${await r.text()}`);
  return r.json();
}

export function useApi<T>(path: string | null, params: Record<string, string | number | null | undefined> = {}) {
  return useQuery<T>({
    queryKey: [path, params],
    queryFn: () => apiGet<T>(path as string, params),
    enabled: path !== null,
    staleTime: 60_000,
  });
}
