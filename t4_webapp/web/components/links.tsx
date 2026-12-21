"use client";

import Link from "next/link";

import { colorFor, pct } from "@/lib/format";
import { useFilters } from "@/lib/use-filters";

/** Customer token link that keeps the current product / segment filters. */
export function CustomerLink({ msisdn, className = "" }: { msisdn: string; className?: string }) {
  const { carry } = useFilters();
  return (
    <Link href={carry(`/client/${msisdn}`)} className={`text-brand-ink font-mono text-xs underline-offset-2 hover:underline ${className}`}>
      {msisdn}
    </Link>
  );
}

/** Site code link to the map, keeping filters and the current layer. */
export function SiteLink({ site, gov }: { site: string; gov?: string }) {
  const { carry, layer } = useFilters();
  const extra: Record<string, string> = { site };
  if (gov) extra.gov = gov;
  if (layer !== "churn") extra.layer = layer;
  return (
    <Link href={carry("/", extra)} className="text-brand-ink font-mono text-xs underline-offset-2 hover:underline">
      {site}
    </Link>
  );
}

/** Churn share or probability: neutral text plus a dot from the same scale as the map. */
export function RiskValue({ value, digits = 1, className = "" }: { value: number | null | undefined; digits?: number; className?: string }) {
  return (
    <span className={`inline-flex items-center gap-1.5 tabular-nums ${className}`}>
      <span className="size-2 shrink-0 rounded-full ring-1 ring-black/10" style={{ background: colorFor("churn", value) }} aria-hidden />
      {pct(value, digits)}
    </span>
  );
}
