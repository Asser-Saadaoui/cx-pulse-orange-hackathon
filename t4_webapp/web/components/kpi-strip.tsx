"use client";

import { Skeleton } from "@/components/ui/skeleton";
import type { Kpis } from "@/lib/api";
import { int, num, pct } from "@/lib/format";

export function KpiStrip({
  k,
  loading,
  error,
  scope,
}: {
  k?: Kpis;
  loading?: boolean;
  error?: boolean;
  scope: string;
}) {
  const items = [
    { label: "Clients actifs", value: int(k?.n_customers), sub: `${int(k?.n_sites)} sites` },
    {
      label: "À risque de churn",
      value: pct(k?.share_high_churn),
      sub: `${int(k?.n_high_churn)} clients · ≈${int(k?.expected_churners == null ? null : Math.round(k.expected_churners))} départs attendus`,
    },
    {
      label: "QoE moyenne",
      value: k?.mean_qoe == null ? "n.é." : `${num(k.mean_qoe, 1)}/100`,
      sub: `${pct(k?.share_low_qoe)} sous 65`,
    },
    {
      label: "Contacts (90 j)",
      value: int(k?.n_contacts_90d),
      sub: `${pct(k?.share_ret)} techniques`,
    },
    {
      label: "Sites dégradés",
      value: int(k?.n_sites_degraded),
      sub: `${int(k?.incidents_30d)} incidents (30 j)`,
    },
  ];
  return (
    <section aria-label={`Chiffres clés, ${scope}`} className="border-foreground/20 border-y">
      <h2 className="sr-only">Chiffres clés · {scope}</h2>
      <dl className="divide-foreground/10 grid grid-cols-2 gap-x-4 sm:grid-cols-3 lg:grid-cols-5 lg:gap-x-0 lg:divide-x">
        {items.map((it) => (
          <div key={it.label} className="flex flex-col gap-0.5 py-2.5 lg:px-4 lg:first:pl-0">
            <dt className="text-muted-foreground text-xs">{it.label}</dt>
            <dd className="text-xl leading-tight font-semibold tracking-[-0.02em] tabular-nums sm:text-[1.375rem]">
              {error ? <span className="text-muted-foreground">—</span> : loading || !k ? <Skeleton className="h-7 w-20" /> : it.value}
            </dd>
            <dd className="text-muted-foreground text-xs tabular-nums">{error ? "indisponible" : k ? it.sub : " "}</dd>
          </div>
        ))}
      </dl>
      <p className="text-muted-foreground border-foreground/10 border-t py-1 text-[11px]">Périmètre : {scope}</p>
    </section>
  );
}
