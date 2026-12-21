"use client";

import { ArrowRightIcon, RadioTowerIcon, TriangleAlertIcon } from "lucide-react";
import Link from "next/link";

import { Badge } from "@/components/ui/badge";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Progress } from "@/components/ui/progress";
import { Separator } from "@/components/ui/separator";
import { Skeleton } from "@/components/ui/skeleton";
import type { Sim, SiteDetail, Stats, Typo, Zone, ZoneDetail } from "@/lib/api";
import { RiskValue } from "@/components/links";
import { int, num, pct, simSentence } from "@/lib/format";
import { useFilters } from "@/lib/use-filters";
import { CreateActionButton } from "@/components/create-action";
import { Button } from "@/components/ui/button";
import { apiPost, useApi, type Meta } from "@/lib/api";
import { useState } from "react";
import { CartesianGrid, Line, LineChart, ReferenceLine, XAxis, YAxis } from "recharts";
import { ChartContainer, ChartTooltip, ChartTooltipContent, type ChartConfig } from "@/components/ui/chart";
import { DownloadIcon, WrenchIcon } from "lucide-react";

function Stat({ label, value, hint }: { label: string; value: string; hint?: string }) {
  return (
    <div className="flex flex-col">
      <span className="text-muted-foreground text-[11px]">{label}</span>
      <span className="text-lg font-semibold tabular-nums">{value}</span>
      {hint && <span className="text-muted-foreground text-[11px]">{hint}</span>}
    </div>
  );
}

function Delta({ v, nat, higherIsWorse = true, fmt }: { v: number | null; nat: number | null; higherIsWorse?: boolean; fmt: (x: number) => string }) {
  if (v == null || nat == null) return null;
  const worse = higherIsWorse ? v > nat : v < nat;
  return (
    <span className={worse ? "text-risk-high" : "text-risk-low"}>
      national {fmt(nat)}
    </span>
  );
}

function StatsBlock({ s, nat }: { s: Stats; nat?: Stats }) {
  return (
    <div className="grid grid-cols-2 gap-3">
      <Stat label="Clients" value={int(s.n_customers)} />
      <Stat label="À risque de churn" value={`${int(s.n_high_churn)}`} hint={pct(s.share_high_churn)} />
      <div className="flex flex-col">
        <span className="text-muted-foreground text-[11px]">QoE moyenne</span>
        <span className="text-lg font-semibold tabular-nums">{s.mean_qoe == null ? "n.é." : `${num(s.mean_qoe, 1)}/100`}</span>
        <span className="text-[11px]">
          {nat && <Delta v={s.mean_qoe} nat={nat.mean_qoe} higherIsWorse={false} fmt={(x) => num(x, 1)} />}
        </span>
      </div>
      <div className="flex flex-col">
        <span className="text-muted-foreground text-[11px]">Part à risque</span>
        <RiskValue value={s.share_high_churn} className="text-lg font-semibold" />
        <span className="text-[11px]">{nat && <Delta v={s.share_high_churn} nat={nat.share_high_churn} fmt={(x) => pct(x)} />}</span>
      </div>
    </div>
  );
}

function Typologies({ t }: { t: Typo[] }) {
  return (
    <div className="flex flex-col gap-2">
      <span className="text-sm font-medium">S&apos;ils appellent : motifs probables (T2)</span>
      {t.map((x) => (
        <div key={x.code} className="flex flex-col gap-1">
          <div className="flex justify-between text-xs">
            <span>
              <span className="font-mono font-medium">{x.code}</span> · {x.label}
            </span>
            <span className="tabular-nums">{pct(x.share, 0)}</span>
          </div>
          <Progress value={100 * x.share} className="h-1.5" />
        </div>
      ))}
    </div>
  );
}

function AtRisk({ rows }: { rows: ZoneDetail["at_risk"] }) {
  const { carry } = useFilters();
  return (
    <div className="flex flex-col gap-1.5">
      <span className="text-sm font-medium">Clients à traiter en premier</span>
      {rows.slice(0, 6).map((r) => (
        <Link
          key={r.msisdn}
          href={carry(`/client/${r.msisdn}`)}
          className="hover:bg-accent focus-visible:ring-ring/50 flex items-center justify-between rounded-md px-2 py-1.5 text-xs outline-none focus-visible:ring-2"
        >
          <span className="font-mono">{r.msisdn}</span>
          <span className="flex items-center gap-3 tabular-nums">
            <RiskValue value={r.churn_score} />
            <span className="text-muted-foreground">QoE {num(r.qoe_score, 0)}</span>
            <ArrowRightIcon className="size-3" />
          </span>
        </Link>
      ))}
    </div>
  );
}

export function NationalPanel({ zones, onSelect, label, fmt, showValue, loading }: { zones: Zone[]; onSelect: (id: string) => void; label: string; fmt: (v: number | null) => string; showValue: boolean; loading?: boolean }) {
  const sorted = [...zones].sort((a, b) => (b.share_high_churn ?? 0) - (a.share_high_churn ?? 0));
  return (
    <Card className="gap-3 shadow-none lg:h-full">
      <CardHeader>
        <CardTitle>Tunisie</CardTitle>
        <CardDescription>Classés par part de clients à risque.</CardDescription>
      </CardHeader>
      <CardContent className="flex flex-col gap-1">
        <div className="text-muted-foreground flex justify-between px-2 text-[11px]">
          <span>Gouvernorat</span>
          <span>{showValue ? `À risque · ${label}` : "À risque · clients"}</span>
        </div>
        {loading &&
          Array.from({ length: 12 }, (_, i) => (
            <div key={i} className="flex items-center justify-between px-2 py-2">
              <Skeleton className="h-4 w-28" />
              <Skeleton className="h-4 w-24" />
            </div>
          ))}
        {sorted.map((z) => (
          <button
            key={z.id}
            type="button"
            onClick={() => onSelect(z.id)}
            className="hover:bg-accent focus-visible:ring-ring/50 flex items-center justify-between rounded-md px-2 py-1.5 text-left text-sm outline-none focus-visible:ring-2"
          >
            <span>{z.name}</span>
            <span className="flex gap-3 tabular-nums">
              <RiskValue value={z.share_high_churn} />
              <span className="text-muted-foreground w-16 text-right">{showValue ? fmt(z.value) : z.n_customers.toLocaleString("fr-FR")}</span>
            </span>
          </button>
        ))}
      </CardContent>
    </Card>
  );
}

function Trend({ now, prev, unit, higherIsWorse = true }: { now?: number | null; prev?: number | null; unit: "pct" | "pts"; higherIsWorse?: boolean }) {
  if (now == null || prev == null) return null;
  const d = unit === "pct" ? 100 * (now - prev) : now - prev;
  if (Math.abs(d) < 0.05) return <span className="text-muted-foreground">stable</span>;
  const worse = higherIsWorse ? d > 0 : d < 0;
  return (
    <span className={worse ? "text-risk-high" : "text-risk-low"}>
      {d > 0 ? "▲" : "▼"} {num(Math.abs(d), 1)} {unit === "pct" ? "pt" : "pts"}
    </span>
  );
}

/** Trend vs previous period, degraded KPIs, recurrence, period and sources (cahier: "fiche" of a zone or site). */
function ZoneFacts({
  stats,
  kpis,
  recurrence,
  recurrentSites,
  period,
  sources,
}: {
  stats: Stats;
  kpis: { label: string; n_sites?: number; value?: number; unit?: string; status?: string }[];
  recurrence?: number | null;
  recurrentSites?: number | null;
  period?: string | null;
  sources?: string[];
}) {
  const p = stats.prev;
  return (
    <div className="flex flex-col gap-3 text-xs">
      {p && (
        <div className="flex flex-col gap-1">
          <span className="text-sm font-medium">Tendance vs mois précédent</span>
          <div className="grid grid-cols-3 gap-2">
            <div>
              <div className="text-muted-foreground">À risque</div>
              <Trend now={stats.share_high_churn} prev={p.share_high_churn} unit="pct" />
            </div>
            <div>
              <div className="text-muted-foreground">Sous 65 (global)</div>
              <Trend now={stats.share_global_low} prev={p.share_global_low} unit="pct" />
            </div>
            <div>
              <div className="text-muted-foreground">QoE moyenne</div>
              <Trend now={stats.mean_qoe} prev={p.mean_qoe} unit="pts" higherIsWorse={false} />
            </div>
          </div>
        </div>
      )}
      {kpis.length > 0 && (
        <div className="flex flex-col gap-1">
          <span className="text-sm font-medium">KPI dégradés</span>
          <ul className="flex flex-col gap-0.5">
            {kpis.map((k) => (
              <li key={k.label} className="flex justify-between gap-2">
                <span>{k.label}</span>
                <span className="text-muted-foreground tabular-nums">
                  {k.n_sites != null ? `${k.n_sites} sites` : `${num(k.value, 1)} ${k.unit ?? ""} · ${k.status}`}
                </span>
              </li>
            ))}
          </ul>
        </div>
      )}
      {recurrence != null && (
        <p>
          <span className="text-muted-foreground">Récurrence : </span>
          {recurrence > 0 ? `dégradé ${recurrence} semaine(s) d'affilée` : "pas de dégradation récurrente"}
          {recurrentSites != null && recurrentSites > 0 ? ` · ${recurrentSites} site(s) dégradés depuis 3 semaines ou plus` : ""}
        </p>
      )}
      <p className="text-muted-foreground">
        Période : {period ? new Date(`${period}-01`).toLocaleDateString("fr-FR", { month: "long", year: "numeric" }) : "n.é."}
        {sources && sources.length ? ` · Sources : ${sources.join(" ; ")}` : ""}
      </p>
    </div>
  );
}

function ZoneExport({ level, id }: { level: "gov" | "deleg"; id: string }) {
  const meta = useApi<Meta>("/meta");
  if (!meta.data?.allow_download || level !== "gov") return null;
  return (
    <Button asChild variant="outline" size="sm">
      <a href={`/api/export/download?kind=customers&gov=${encodeURIComponent(id)}&n=500`} download>
        <DownloadIcon /> Exporter les clients
      </a>
    </Button>
  );
}


/** M9: estimate the effect of fixing this site. */
function SimulateFix({ site }: { site: string }) {
  const [r, setR] = useState<Sim | null>(null);
  const [busy, setBusy] = useState(false);
  return (
    <div className="flex flex-col gap-2">
      <Button
        variant="outline"
        size="sm"
        disabled={busy}
        onClick={async () => {
          setBusy(true);
          try {
            setR(await apiPost<Sim>("/simulate", { sites: [site] }));
          } finally {
            setBusy(false);
          }
        }}
      >
        <WrenchIcon /> Simuler la réparation
      </Button>
      {r && (
        <div className="border-foreground/10 border-t pt-2 text-xs">
          <p className="font-medium">Si le site est réparé : {simSentence(r)}</p>
          <p className="text-muted-foreground mt-1">{r.method}</p>
        </div>
      )}
    </div>
  );
}

/** One-glance answer to "why is this zone red?": main network cause, main contact reason, site to fix. */
function WhySummary({ z }: { z: ZoneDetail }) {
  const typo = z.top_typologies[0];
  const site = z.worst_sites[0];
  const worse = (z.stats.share_high_churn ?? 0) > (z.national.share_high_churn ?? 0);
  return (
    <div className="text-sm">
      <p className="font-medium">
        {worse ? "Pourquoi ce taux de risque" : "En résumé"} : {pct(z.stats.share_high_churn)} de clients à risque, contre{" "}
        {pct(z.national.share_high_churn)} au national ; QoE {num(z.stats.mean_qoe, 1)} contre {num(z.national.mean_qoe, 1)}.
      </p>
      <ul className="text-muted-foreground mt-1.5 flex list-disc flex-col gap-0.5 pl-4 text-xs">
        {z.top_rca && (
          <li>
            Réseau : <span className="text-foreground">{z.top_rca}</span>, {pct(z.degradation)} des heures chargées dégradées
          </li>
        )}
        {typo && (
          <li>
            S&apos;ils appellent, motif le plus probable : <span className="text-foreground">{typo.label}</span> ({pct(typo.share, 0)})
          </li>
        )}
        {site && (
          <li>
            À réparer d&apos;abord : <span className="text-foreground font-mono">{site.site}</span> ({site.deleg_name})
          </li>
        )}
      </ul>
    </div>
  );
}

export function ZonePanel({ z, loading, onSite }: { z?: ZoneDetail; loading?: boolean; onSite: (site: string) => void }) {
  if (loading || !z) return <PanelSkeleton />;
  return (
    <Card className="gap-3 shadow-none lg:h-full">
      <CardHeader>
        <CardTitle className="text-lg">{z.name}</CardTitle>
        <CardDescription>
          {z.level === "gov" ? "Gouvernorat" : "Délégation"} · {z.n_sites} sites · comparé au national
        </CardDescription>
      </CardHeader>
      <CardContent className="flex flex-col gap-4">
        <WhySummary z={z} />
        <div className="border-foreground/10 grid grid-cols-3 gap-2 border-y py-2 text-xs">
          <div>
            <div className="text-muted-foreground">Sites</div>
            <div className="font-semibold">{z.n_sites}</div>
          </div>
          <div>
            <div className="text-muted-foreground">Heures dégradées</div>
            <div className="font-semibold">{pct(z.degradation)}</div>
          </div>
          <div>
            <div className="text-muted-foreground">Incidents 30 j</div>
            <div className="font-semibold">{z.incidents_30d}</div>
          </div>
        </div>
        <Typologies t={z.top_typologies} />
        <ZoneFacts
          stats={z.stats}
          kpis={z.degraded_kpis ?? []}
          recurrence={z.recurrence_weeks}
          recurrentSites={z.n_sites_recurrent}
          period={z.period}
          sources={z.sources}
        />
        <div className="flex flex-wrap gap-2">
          <CreateActionButton
            t={{ kind: "zone", target: z.id, label: `${z.level === "gov" ? "Gouvernorat" : "Délégation"} ${z.name}`, suggestion: `Plan d'action ${z.name} : ${z.top_rca ?? "audit réseau"}` }}
          />
          <ZoneExport level={z.level} id={z.id} />
        </div>
        <Separator />
        <div className="flex flex-col gap-1.5">
          <span className="text-sm font-medium">Sites à réparer en premier</span>
          {z.worst_sites.map((s) => (
            <button
              key={s.site}
              type="button"
              onClick={() => onSite(s.site)}
              className="hover:bg-accent focus-visible:ring-ring/50 flex items-center justify-between rounded-md px-2 py-1.5 text-left text-xs outline-none focus-visible:ring-2"
            >
              <span className="flex items-center gap-1.5">
                <RadioTowerIcon className="size-3" />
                <span className="font-mono">{s.site}</span>
                <span className="text-muted-foreground">{s.deleg_name}</span>
              </span>
              <span className="tabular-nums">
                {s.n_high_churn} à risque · {pct(s.degradation_rate, 0)}
              </span>
            </button>
          ))}
        </div>
        <Separator />
        <AtRisk rows={z.at_risk} />
      </CardContent>
    </Card>
  );
}

type WeekPoint = { week: string; kind: string; degradation: number | null };
const DEGRADED_SHARE = 0.3; // same threshold as the API (store.DEGRADED): a degraded site
const TREND_WEEKS = 12;
const trendConfig = { degradation: { label: "Heures dégradées", color: "var(--chart-2)" } } satisfies ChartConfig;

/** The site's last 12 weeks of degraded busy hours, against the 30 % line: is the problem new or chronic? */
function SiteTrend({ site }: { site: string }) {
  const q = useApi<{ available: boolean; series: WeekPoint[] }>("/forecast", { site });
  if (!q.data) return <Skeleton className="h-36 w-full" />;
  const pts = q.data.available
    ? q.data.series.filter((p) => p.kind === "observé" && p.degradation != null).slice(-TREND_WEEKS)
    : [];
  if (pts.length < 2) return null;
  const above = pts.filter((p) => (p.degradation ?? 0) >= DEGRADED_SHARE).length;
  let streak = 0;
  for (let i = pts.length - 1; i >= 0 && (pts[i].degradation ?? 0) >= DEGRADED_SHARE; i--) streak++;
  const short = (w: string) => new Date(w).toLocaleDateString("fr-FR", { day: "2-digit", month: "short" });
  const summary =
    above === 0
      ? `Sous le seuil de 30 % les ${pts.length} dernières semaines.`
      : streak >= 3
        ? `Problème installé : au-dessus de 30 % depuis ${streak} semaines d'affilée (${above}/${pts.length} semaines).`
        : `Au-dessus de 30 % ${above} semaine${above > 1 ? "s" : ""} sur ${pts.length}.`;
  return (
    <div className="flex flex-col gap-1.5">
      <div>
        <span className="text-sm font-medium">Heures dégradées, {pts.length} dernières semaines</span>
        <p className="text-muted-foreground text-xs">{summary}</p>
      </div>
      <ChartContainer config={trendConfig} className="h-32 w-full">
        <LineChart data={pts} margin={{ left: 0, right: 8, top: 6, bottom: 0 }} accessibilityLayer>
          <CartesianGrid vertical={false} strokeDasharray="2 4" />
          <XAxis dataKey="week" tickFormatter={short} tickLine={false} axisLine={false} minTickGap={24} fontSize={10} />
          <YAxis
            tickFormatter={(v) => `${Math.round(100 * v)}%`} // no space: the chart wraps labels at spaces
            tickLine={false}
            axisLine={false}
            width={40}
            fontSize={10}
            domain={[0, 1]}
            ticks={[0, DEGRADED_SHARE, 1]}
          />
          <ReferenceLine
            y={DEGRADED_SHARE}
            stroke="var(--muted-foreground)"
            strokeDasharray="4 3"
            label={{ value: "seuil", position: "insideTopRight", fontSize: 10, fill: "var(--muted-foreground)" }}
          />
          <Line dataKey="degradation" stroke="var(--color-degradation)" strokeWidth={2} dot={{ r: 2 }} activeDot={{ r: 4 }} isAnimationActive={false} />
          <ChartTooltip
            content={
              <ChartTooltipContent
                labelFormatter={(v) => `Semaine du ${short(String(v))}`}
                formatter={(v) => (
                  <span className="flex w-full justify-between gap-3">
                    <span className="text-muted-foreground">Heures dégradées</span>
                    <span className="font-medium tabular-nums">{pct(Number(v), 0)}</span>
                  </span>
                )}
              />
            }
          />
        </LineChart>
      </ChartContainer>
      <table className="sr-only">
        <caption>Heures chargées dégradées par semaine, site {site}</caption>
        <tbody>
          {pts.map((p) => (
            <tr key={p.week}>
              <th>Semaine du {short(p.week)}</th>
              <td>{pct(p.degradation, 0)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function SitePanel({ s, loading }: { s?: SiteDetail; loading?: boolean }) {
  if (loading || !s) return <PanelSkeleton />;
  const urgent = s.rank_in_gov <= 3;
  return (
    <Card className="gap-3 shadow-none lg:h-full">
      <CardHeader>
        <CardTitle className="flex items-center gap-2 font-mono text-lg">
          <RadioTowerIcon className="size-4" aria-hidden /> {s.site}
        </CardTitle>
        <CardDescription>
          Site · {s.deleg_name}, {s.gov_name}
        </CardDescription>
        {urgent && (
          <Badge className="w-fit bg-red-700 text-white">
            <TriangleAlertIcon /> À traiter en priorité ({s.rank_in_gov}/{s.n_sites_in_gov} du gouvernorat)
          </Badge>
        )}
      </CardHeader>
      <CardContent className="flex flex-col gap-4">
        <StatsBlock s={s.stats} />
        <div className="border-foreground/10 grid grid-cols-2 gap-2 border-y py-2 text-xs">
          <div>
            <div className="text-muted-foreground">Heures chargées dégradées</div>
            <div className="font-semibold">{pct(s.degradation_rate)}</div>
          </div>
          <div>
            <div className="text-muted-foreground">Incidents (30 j)</div>
            <div className="font-semibold">
              {s.incidents_30d} · {int(s.incident_minutes_30d)} min
            </div>
          </div>
          <div>
            <div className="text-muted-foreground">Cause principale (RCA)</div>
            <div className="font-semibold">{s.top_rca}</div>
          </div>
          <div>
            <div className="text-muted-foreground">Technologies · cellules</div>
            <div className="font-semibold">
              {s.technologies} · {s.n_cells}
            </div>
          </div>
        </div>
        <SiteTrend site={s.site} />
        <Typologies t={s.top_typologies} />
        <ZoneFacts
          stats={s.stats}
          kpis={s.degraded_kpis ?? []}
          recurrence={s.recurrence_weeks}
          period={s.period}
          sources={s.sources}
        />
        <div className="flex flex-wrap gap-2">
          <CreateActionButton t={{ kind: "site", target: s.site, label: `Site ${s.site} (${s.deleg_name})`, suggestion: `${s.site} : ${s.top_rca}, intervention réseau` }} />
        </div>
        <SimulateFix site={s.site} />
        <Separator />
        <AtRisk rows={s.at_risk} />
        <p className="text-muted-foreground text-[11px]">Coordonnées des sites arrondies à environ 1 km.</p>
      </CardContent>
    </Card>
  );
}

function PanelSkeleton() {
  return (
    <Card className="h-full">
      <CardContent className="flex flex-col gap-3">
        <Skeleton className="h-6 w-40" />
        <Skeleton className="h-24 w-full" />
        <Skeleton className="h-32 w-full" />
        <Skeleton className="h-40 w-full" />
      </CardContent>
    </Card>
  );
}
