"use client";

import { ArrowLeftRightIcon } from "lucide-react";
import Link from "next/link";

import { RiskValue } from "@/components/links";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Skeleton } from "@/components/ui/skeleton";
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group";
import { useApi, type Meta, type Stats, type ZoneDetail } from "@/lib/api";
import { int, num, pct } from "@/lib/format";
import { useFilters } from "@/lib/use-filters";
import { useSearchParams } from "next/navigation";

type Row = { label: string; a: number | null | undefined; b: number | null | undefined; kind: "pct" | "score" | "int" | "per1000"; higherIsWorse: boolean };

function rows(a: Stats, b: Stats, degA?: number | null, degB?: number | null): Row[] {
  return [
    { label: "Clients", a: a.n_customers, b: b.n_customers, kind: "int", higherIsWorse: false },
    { label: "À risque de churn", a: a.share_high_churn, b: b.share_high_churn, kind: "pct", higherIsWorse: true },
    { label: "Sous 65 (score global)", a: a.share_global_low, b: b.share_global_low, kind: "pct", higherIsWorse: true },
    { label: "Score global moyen", a: a.mean_global, b: b.mean_global, kind: "score", higherIsWorse: false },
    { label: "QoE moyenne", a: a.mean_qoe, b: b.mean_qoe, kind: "score", higherIsWorse: false },
    { label: "Score réseau (QoS) des clients", a: a.mean_qos, b: b.mean_qos, kind: "score", higherIsWorse: false },
    { label: "Réclamations / 1 000 clients", a: a.complaints_per_1000, b: b.complaints_per_1000, kind: "per1000", higherIsWorse: true },
    { label: "Contacts techniques / 1 000 clients (90 j)", a: a.tech_per_1000, b: b.tech_per_1000, kind: "per1000", higherIsWorse: true },
    { label: "Part des contacts qui sont techniques", a: a.share_ret, b: b.share_ret, kind: "pct", higherIsWorse: true },
    ...(degA !== undefined ? [{ label: "Heures chargées dégradées", a: degA, b: degB, kind: "pct" as const, higherIsWorse: true }] : []),
  ];
}

function fmt(v: number | null | undefined, kind: Row["kind"]) {
  if (v == null) return "n.é.";
  return kind === "pct" ? pct(v) : kind === "score" ? `${num(v, 1)}/100` : kind === "per1000" ? num(v, 0) : int(v);
}

function CompareTable({ title, la, lb, data }: { title: string; la: string; lb: string; data: Row[] }) {
  return (
    <Card className="shadow-none">
      <CardHeader>
        <CardTitle>{title}</CardTitle>
        <CardDescription>La colonne la plus défavorable est marquée en rouge, la plus favorable en vert.</CardDescription>
      </CardHeader>
      <CardContent>
        <table className="w-full text-sm">
          <thead>
            <tr className="text-muted-foreground border-b text-left text-xs">
              <th className="py-2 font-medium">Indicateur</th>
              <th className="py-2 text-right font-medium">{la}</th>
              <th className="py-2 text-right font-medium">{lb}</th>
              <th className="py-2 text-right font-medium">Écart</th>
            </tr>
          </thead>
          <tbody>
            {data.map((r) => {
              const both = r.a != null && r.b != null && r.kind !== "int";
              const aWorse = both && (r.higherIsWorse ? r.a! > r.b! : r.a! < r.b!);
              const bWorse = both && (r.higherIsWorse ? r.b! > r.a! : r.b! < r.a!);
              const tone = (worse: boolean, other: boolean) => (worse ? "text-risk-high font-medium" : other ? "text-risk-low" : "");
              const diff = r.a != null && r.b != null ? r.b - r.a : null;
              return (
                <tr key={r.label} className="border-b last:border-0">
                  <td className="py-2">{r.label}</td>
                  <td className={`py-2 text-right tabular-nums ${tone(aWorse, bWorse)}`}>
                    {r.label === "À risque de churn" ? <RiskValue value={r.a} /> : fmt(r.a, r.kind)}
                  </td>
                  <td className={`py-2 text-right tabular-nums ${tone(bWorse, aWorse)}`}>
                    {r.label === "À risque de churn" ? <RiskValue value={r.b} /> : fmt(r.b, r.kind)}
                  </td>
                  <td className="text-muted-foreground py-2 text-right tabular-nums">
                    {diff == null
                      ? "—"
                      : r.kind === "pct"
                        ? `${diff > 0 ? "+" : ""}${num(100 * diff, 1)} pt`
                        : `${diff > 0 ? "+" : ""}${num(diff, r.kind === "int" ? 0 : 1)}`}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </CardContent>
    </Card>
  );
}

function GovSelect({ value, onChange, label, govs }: { value: string | null; onChange: (v: string) => void; label: string; govs: Meta["gouvernorats"] }) {
  return (
    <Select value={value ?? undefined} onValueChange={onChange}>
      <SelectTrigger className="w-52" aria-label={label}>
        <SelectValue placeholder={label} />
      </SelectTrigger>
      <SelectContent>
        {govs.map((g) => (
          <SelectItem key={g.id} value={g.id}>
            {g.name}
          </SelectItem>
        ))}
      </SelectContent>
    </Select>
  );
}

export default function ComparePage() {
  const f = useFilters();
  const sp = useSearchParams();
  const mode = sp.get("mode") === "periodes" ? "periodes" : "zones";
  const a = sp.get("a") ?? "TN-42";
  const b = sp.get("b") ?? "TN-61";
  const meta = useApi<Meta>("/meta");
  const common = { product: f.product, segment: f.segment, offer: f.offer, usage: f.usage, period: f.period === "month" ? null : f.period };
  const za = useApi<ZoneDetail>(`/zone/gov/${a}`, common);
  const zb = useApi<ZoneDetail>(mode === "zones" ? `/zone/gov/${b}` : null, common);
  const govs = meta.data?.gouvernorats ?? [];

  let table = null;
  if (za.data && (mode === "periodes" || zb.data)) {
    if (mode === "zones" && zb.data) {
      table = (
        <CompareTable
          title={`${za.data.name} et ${zb.data.name}`}
          la={za.data.name}
          lb={zb.data.name}
          data={rows(za.data.stats, zb.data.stats, za.data.degradation, zb.data.degradation)}
        />
      );
    } else {
      const s = za.data.stats;
      const prev: Stats = {
        ...s,
        share_high_churn: s.prev?.share_high_churn ?? null,
        share_global_low: s.prev?.share_global_low ?? null,
        mean_qoe: s.prev?.mean_qoe ?? null,
        mean_global: null,
        mean_qos: null,
        complaints_per_1000: null,
        share_ret: null,
        tech_per_1000: null,
      };
      table = (
        <CompareTable
          title={`${za.data.name} : octobre et novembre 2026`}
          la="Octobre"
          lb="Novembre"
          data={rows(prev, s).filter((r) => r.a != null || r.label === "Clients")}
        />
      );
    }
  }

  return (
    <div className="flex flex-col gap-4">
      <div>
        <h1 className="text-xl font-semibold">Comparer</h1>
        <p className="text-muted-foreground text-sm">Deux gouvernorats côte à côte, ou le même gouvernorat sur deux périodes. Les filtres du haut s&apos;appliquent.</p>
      </div>
      <div className="flex flex-wrap items-center gap-3">
        <ToggleGroup type="single" variant="outline" size="sm" value={mode} onValueChange={(v) => v && f.set({ mode: v === "zones" ? null : v }, { push: true })}>
          <ToggleGroupItem value="zones">Deux zones</ToggleGroupItem>
          <ToggleGroupItem value="periodes">Deux périodes</ToggleGroupItem>
        </ToggleGroup>
        <GovSelect value={a} onChange={(v) => f.set({ a: v }, { push: true })} label="Zone A" govs={govs} />
        {mode === "zones" && (
          <>
            <ArrowLeftRightIcon className="text-muted-foreground size-4" aria-hidden />
            <GovSelect value={b} onChange={(v) => f.set({ b: v }, { push: true })} label="Zone B" govs={govs} />
          </>
        )}
      </div>
      {table ?? <Skeleton className="h-80 w-full rounded-xl" />}
      <p className="text-muted-foreground text-xs">
        Ouvrir sur la carte :{" "}
        <Link className="text-brand-ink underline-offset-2 hover:underline" href={f.carry("/", { gov: a })}>
          zone A
        </Link>
        {mode === "zones" && (
          <>
            {" · "}
            <Link className="text-brand-ink underline-offset-2 hover:underline" href={f.carry("/", { gov: b })}>
              zone B
            </Link>
          </>
        )}
        . Une différence entre zones est une association, pas une cause.
      </p>
    </div>
  );
}
