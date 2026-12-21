"use client";

import { WrenchIcon } from "lucide-react";
import { useSearchParams } from "next/navigation";
import { useMemo, useState } from "react";
import { Area, CartesianGrid, ComposedChart, Line, ReferenceArea, XAxis, YAxis } from "recharts";

import { CreateActionButton } from "@/components/create-action";
import { Grid, header, type Col } from "@/components/grid";
import { facet, numberField, selectField, textField, type TableFilters } from "@/components/table-filters";
import { SiteLink } from "@/components/links";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { ChartContainer, ChartTooltip, ChartTooltipContent, type ChartConfig } from "@/components/ui/chart";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Skeleton } from "@/components/ui/skeleton";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group";
import { apiPost, useApi, type Meta, type Sim } from "@/lib/api";
import { int, num, pct, simSentence } from "@/lib/format";
import { useFilters } from "@/lib/use-filters";

type PlanRow = {
  site: string;
  gov_name: string;
  deleg_name: string;
  region: string;
  degradation: number;
  recurrence_weeks: number;
  n_impacted: number;
  n_low: number;
  value_at_stake: number;
  score_qos: number | null;
  top_rca: string;
  action: string;
  plan_score: number;
};
type Region = { region: string; n_sites: number; n_degraded: number; share_degraded: number; impacted_customers: number; mean_degradation: number; top_rca: string | null; trend: number | null };
type Degraded = { rule: string; threshold: number; threshold_note: string | null; n_degraded: number; n_impacted: number; plan: PlanRow[]; regions: Region[] };
type Point = { week: string; kind: "observé" | "prévu"; degradation: number; lower: number | null; upper: number | null; users: number };
type Ev = { id: string; name: string; start: string; end: string; kind: string; in_history?: boolean; before?: number | null; during?: number | null; after?: number | null };
type Forecast = { available: boolean; scope: string; series: Point[]; events: Ev[]; next_peak: Point | null; method: string };

const GRAN = { day: "Jour", week: "Semaine", month: "Mois" } as const;

function GovPicker() {
  const f = useFilters();
  const meta = useApi<Meta>("/meta");
  return (
    <Select value={f.gov ?? "all"} onValueChange={(v) => f.set({ gov: v === "all" ? null : v }, { push: true })}>
      <SelectTrigger className="w-52" aria-label="Gouvernorat">
        <SelectValue />
      </SelectTrigger>
      <SelectContent>
        <SelectItem value="all">Toute la Tunisie</SelectItem>
        {meta.data?.gouvernorats.map((g) => (
          <SelectItem key={g.id} value={g.id}>
            {g.name}
          </SelectItem>
        ))}
      </SelectContent>
    </Select>
  );
}

function DegradedTab() {
  const f = useFilters();
  // same window as the header's "Période" filter
  const gran = f.period as keyof typeof GRAN;
  const d = useApi<Degraded>("/degraded", { granularity: gran, gov: f.gov });
  const [sim, setSim] = useState<Sim | null>(null);
  const [topN, setTopN] = useState(5);

  const cols = useMemo<Col<PlanRow>[]>(
    () => [
      { accessorKey: "site", header: header("Site"), size: 105, cell: ({ row }) => <SiteLink site={row.original.site} /> },
      {
        accessorKey: "deleg_name",
        header: header("Zone"),
        size: 180,
        cell: ({ row }) => (
          <span className="text-xs">
            {row.original.deleg_name}, {row.original.gov_name}
          </span>
        ),
      },
      { accessorKey: "degradation", header: header("Dégradation", "Part des heures chargées dégradées sur la période choisie."), size: 125, cell: (i) => pct(i.getValue() as number, 0) },
      {
        accessorKey: "recurrence_weeks",
        header: header("Récurrence", "Nombre de semaines d'affilée où le site est dégradé."),
        size: 120,
        cell: (i) => `${i.getValue() as number} sem.`,
      },
      { accessorKey: "n_impacted", header: header("Clients impactés"), size: 130, cell: (i) => int(i.getValue() as number) },
      { accessorKey: "top_rca", header: header("Cause", "Cause principale (analyse de cause racine des KPI radio)."), size: 125, cell: (i) => <span>{i.getValue() as string}</span> },
      { accessorKey: "action", header: header("Action curative"), size: 230, cell: (i) => <span className="text-xs">{i.getValue() as string}</span> },
      { accessorKey: "value_at_stake", header: header("Valeur en jeu", "Somme, sur les clients du site avec QoE < 65, de probabilité nette × rang de valeur."), size: 125, cell: (i) => num(i.getValue() as number, 2) },
      { accessorKey: "plan_score", header: header("Priorité", "Valeur en jeu × (1 − QoS/100) × (1 + récurrence / 4) : la même règle que Actions › sites."), size: 105, cell: (i) => <span className="font-semibold">{num(i.getValue() as number, 2)}</span> },
      {
        id: "create",
        header: () => <span className="sr-only">Créer une action</span>,
        size: 170,
        cell: ({ row }) => (
          <CreateActionButton
            t={{ kind: "site", target: row.original.site, label: `Site ${row.original.site} (${row.original.deleg_name})`, suggestion: `${row.original.site} : ${row.original.action}` }}
          />
        ),
      },
    ],
    [],
  );

  if (!d.data) return <Skeleton className="h-96 w-full rounded-xl" />;
  const plan = d.data.plan;
  const planFilters: TableFilters<PlanRow> = {
    fields: [
      textField("site", "Site", "Zxx_####"),
      selectField("region", "Région", facet(plan, (x) => x.region)),
      selectField("gov_name", "Gouvernorat", facet(plan, (x) => x.gov_name)),
      selectField("top_rca", "Cause", facet(plan, (x) => x.top_rca)),
      selectField("action", "Action curative", facet(plan, (x) => x.action)),
      numberField("degradation", "Dégradation (%)"),
      numberField("recurrence_weeks", "Récurrence (semaines)"),
      numberField("n_impacted", "Clients impactés"),
      numberField("value_at_stake", "Valeur en jeu"),
      numberField("plan_score", "Priorité"),
    ],
    accessors: { degradation: (x) => 100 * x.degradation },
  };
  const runSim = async () => setSim(await apiPost<Sim>("/simulate", { sites: d.data!.plan.slice(0, topN).map((p) => p.site) }));

  return (
    <div className="flex flex-col gap-4">
      <div className="flex flex-wrap items-center gap-3">
        <ToggleGroup type="single" variant="outline" size="sm" value={gran} onValueChange={(v) => v && f.set({ period: v === "month" ? null : v, gran: null })} aria-label="Granularité">
          {Object.entries(GRAN).map(([k, v]) => (
            <ToggleGroupItem key={k} value={k}>
              {v}
            </ToggleGroupItem>
          ))}
        </ToggleGroup>
        <span className="text-muted-foreground text-sm">
          {d.data.n_degraded} sites dégradés (≥ {pct(d.data.threshold, 0)} des heures chargées), {int(d.data.n_impacted)} clients impactés
        </span>
        {d.data.threshold_note && <span className="text-risk-mid basis-full text-xs">{d.data.threshold_note}</span>}
      </div>

      <Card className="shadow-none">
        <CardHeader>
          <CardTitle>Synthèse mensuelle par région</CardTitle>
          <CardDescription>Tendance par rapport au mois précédent.</CardDescription>
        </CardHeader>
        <CardContent className="overflow-x-auto">
          <table className="w-full min-w-[640px] text-sm">
            <thead>
              <tr className="text-muted-foreground border-b text-left text-xs">
                <th className="py-2 font-medium">Région</th>
                <th className="py-2 text-right font-medium">Sites dégradés</th>
                <th className="py-2 text-right font-medium">Clients impactés</th>
                <th className="py-2 text-right font-medium">Dégradation moyenne</th>
                <th className="py-2 text-right font-medium">Tendance</th>
                <th className="py-2 pl-6 font-medium">Cause dominante</th>
              </tr>
            </thead>
            <tbody>
              {d.data.regions.map((r) => (
                <tr key={r.region} className="border-b last:border-0">
                  <td className="py-2 font-medium">{r.region}</td>
                  <td className="py-2 text-right tabular-nums">
                    {r.n_degraded}/{r.n_sites} ({pct(r.share_degraded, 0)})
                  </td>
                  <td className="py-2 text-right tabular-nums">{int(r.impacted_customers)}</td>
                  <td className="py-2 text-right tabular-nums">{pct(r.mean_degradation, 0)}</td>
                  <td className={`py-2 text-right tabular-nums ${r.trend != null && r.trend > 0.005 ? "text-risk-high" : r.trend != null && r.trend < -0.005 ? "text-risk-low" : "text-muted-foreground"}`}>
                    {r.trend == null ? "—" : `${r.trend > 0 ? "▲" : r.trend < 0 ? "▼" : ""} ${num(100 * Math.abs(r.trend), 1)} pt`}
                  </td>
                  <td className="py-2 pl-6">{r.top_rca ?? "—"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </CardContent>
      </Card>

      <Card className="shadow-none">
        <CardHeader>
          <CardTitle>Plan d&apos;action curatif</CardTitle>
          <CardDescription>
            <span className="text-foreground font-medium">Règle</span> · {d.data.rule}
          </CardDescription>
        </CardHeader>
        <CardContent className="flex flex-col gap-3">
          <div className="border-foreground/10 flex flex-wrap items-center gap-3 border-y py-2.5 text-sm">
            <span className="font-medium">Simuler la réparation des</span>
            <Select value={String(topN)} onValueChange={(v) => setTopN(Number(v))}>
              <SelectTrigger size="sm" className="w-20" aria-label="Nombre de sites">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                {[1, 3, 5, 10, 20].map((n) => (
                  <SelectItem key={n} value={String(n)}>
                    {n}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
            <span>premiers sites du plan</span>
            <Button size="sm" onClick={runSim}>
              <WrenchIcon /> Simuler
            </Button>
            {sim && (
              <p className="basis-full">
                <span className="font-medium">
                  {int(sim.n_customers)} clients : {simSentence(sim)}
                </span>{" "}
                <span className="text-muted-foreground text-xs">{sim.method}</span>
              </p>
            )}
          </div>
          <Grid<PlanRow> key={`${gran}-${f.gov}`} data={d.data.plan} columns={cols} rowId={(r) => r.site} pageSize={10} filters={planFilters} />
        </CardContent>
      </Card>
    </div>
  );
}

const chartConfig = {
  degradation: { label: "Heures dégradées", color: "var(--chart-2)" },
  band: { label: "Intervalle de prévision", color: "var(--chart-2)" },
} satisfies ChartConfig;

function ForecastTab() {
  const f = useFilters();
  const q = useApi<Forecast>("/forecast", { gov: f.gov, site: f.site });
  if (!q.data) return <Skeleton className="h-96 w-full rounded-xl" />;
  if (!q.data.available) return <p className="text-muted-foreground text-sm">Pas encore de prévision de dégradation pour ces données.</p>;
  const data = q.data.series.map((p) => ({
    week: p.week,
    observed: p.kind === "observé" ? p.degradation : null,
    predicted: p.kind === "prévu" ? p.degradation : null,
    band: p.kind === "prévu" ? [p.lower, p.upper] : null,
  }));
  // link the two lines at the last observed week
  const lastObs = [...data].reverse().find((d) => d.observed != null);
  if (lastObs) lastObs.predicted = lastObs.observed;
  const first = data[0]?.week;
  const last = data[data.length - 1]?.week;
  const visible = q.data.events.filter((e) => e.end >= (first ?? "") && e.start <= (last ?? ""));
  const short = (w: string) => new Date(w).toLocaleDateString("fr-FR", { day: "2-digit", month: "short" });
  return (
    <div className="flex flex-col gap-4">
      <Card className="shadow-none">
        <CardHeader>
          <CardTitle>Dégradation prévue · {q.data.scope}</CardTitle>
          <CardDescription>
            Part des heures chargées dégradées, par semaine : observé jusqu&apos;à fin novembre, prévu ensuite avec son intervalle. Les bandes grises
            marquent les événements.
            {q.data.next_peak && ` Pic prévu : ${pct(q.data.next_peak.degradation, 0)} la semaine du ${short(q.data.next_peak.week)}.`}
          </CardDescription>
        </CardHeader>
        <CardContent>
          <ChartContainer config={chartConfig} className="h-72 w-full">
            <ComposedChart data={data} margin={{ left: 4, right: 12, top: 8 }}>
              <CartesianGrid vertical={false} />
              <XAxis dataKey="week" tickFormatter={short} tickLine={false} axisLine={false} minTickGap={28} fontSize={11} />
              <YAxis tickFormatter={(v) => `${Math.round(100 * v)} %`} tickLine={false} axisLine={false} width={44} fontSize={11} domain={[0, "auto"]} />
              {visible.map((e) => (
                <ReferenceArea
                  key={e.id}
                  x1={data.find((d) => d.week >= e.start)?.week ?? e.start}
                  x2={[...data].reverse().find((d) => d.week <= e.end)?.week ?? e.end}
                  fill="#a1a1aa"
                  fillOpacity={0.15}
                  label={{ value: e.name, position: "insideTop", fontSize: 10, fill: "#52525b" }}
                />
              ))}
              <Area dataKey="band" stroke="none" fill="var(--color-band)" fillOpacity={0.15} isAnimationActive={false} />
              <Line dataKey="observed" stroke="var(--color-degradation)" strokeWidth={2} dot={false} isAnimationActive={false} name="Observé" />
              <Line dataKey="predicted" stroke="var(--color-degradation)" strokeWidth={2} strokeDasharray="5 4" dot={false} isAnimationActive={false} name="Prévu" />
              <ChartTooltip content={<ChartTooltipContent labelFormatter={(v) => `Semaine du ${short(String(v))}`} />} />
            </ComposedChart>
          </ChartContainer>
          <p className="text-muted-foreground mt-2 text-xs">{q.data.method} Une prévision n&apos;est jamais certaine.</p>
        </CardContent>
      </Card>
      <Card className="shadow-none">
        <CardHeader>
          <CardTitle>Événements : avant, pendant, après</CardTitle>
          <CardDescription>Dégradation moyenne 4 semaines avant, pendant et 4 semaines après chaque événement. Dates approximatives.</CardDescription>
        </CardHeader>
        <CardContent className="overflow-x-auto">
          <table className="w-full min-w-[560px] text-sm">
            <thead>
              <tr className="text-muted-foreground border-b text-left text-xs">
                <th className="py-2 font-medium">Événement</th>
                <th className="py-2 font-medium">Dates</th>
                <th className="py-2 text-right font-medium">Avant</th>
                <th className="py-2 text-right font-medium">Pendant</th>
                <th className="py-2 text-right font-medium">Après</th>
              </tr>
            </thead>
            <tbody>
              {q.data.events.map((e) => (
                <tr key={e.id} className="border-b last:border-0">
                  <td className="py-2 font-medium">{e.name}</td>
                  <td className="text-muted-foreground py-2 text-xs">
                    {short(e.start)} – {short(e.end)}
                  </td>
                  <td className="py-2 text-right tabular-nums">{pct(e.before, 0)}</td>
                  <td className={`py-2 text-right tabular-nums ${e.during != null && e.before != null && e.during > e.before + 0.01 ? "text-risk-high font-medium" : ""}`}>
                    {e.during == null ? <Badge variant="outline">à venir, anticipé</Badge> : pct(e.during, 0)}
                  </td>
                  <td className="py-2 text-right tabular-nums">{pct(e.after, 0)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </CardContent>
      </Card>
    </div>
  );
}

export default function ReseauPage() {
  const f = useFilters();
  const tab = useSearchParams().get("tab") ?? "degrades";
  return (
    <div className="flex flex-col gap-4">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold">Réseau</h1>
          <p className="text-muted-foreground text-sm">Où le réseau se dégrade, quoi réparer d&apos;abord, et ce qui est attendu dans les prochaines semaines.</p>
        </div>
        <GovPicker />
      </div>
      <Tabs value={tab} onValueChange={(v) => f.set({ tab: v === "degrades" ? null : v }, { push: true })}>
        <TabsList>
          <TabsTrigger value="degrades">Zones dégradées et plan</TabsTrigger>
          <TabsTrigger value="previsions">Prévisions et événements</TabsTrigger>
        </TabsList>
        <TabsContent value="degrades">
          <DegradedTab />
        </TabsContent>
        <TabsContent value="previsions">
          <ForecastTab />
        </TabsContent>
      </Tabs>
    </div>
  );
}
