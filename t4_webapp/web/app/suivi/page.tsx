"use client";

import { InfoIcon } from "lucide-react";
import { useSearchParams } from "next/navigation";
import { useMemo } from "react";
import { Area, CartesianGrid, ComposedChart, Line, XAxis, YAxis } from "recharts";

import { customerColumns, customerFilters } from "@/components/customer-columns";
import { Grid } from "@/components/grid";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { ChartContainer, ChartTooltip, ChartTooltipContent, type ChartConfig } from "@/components/ui/chart";
import { Progress } from "@/components/ui/progress";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Skeleton } from "@/components/ui/skeleton";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { useApi, type CustomerRow, type Meta } from "@/lib/api";
import { int, num, pct } from "@/lib/format";
import { useFilters } from "@/lib/use-filters";

type Complaints = {
  available: boolean;
  n_customers: number;
  families: { family: string; volume: number; per_1000: number; customers: number }[];
  multi_complainants: number;
  unresolved: number;
  definitions: { multi: string; unresolved: string };
  by_gov: { gov_id: string; gov_name: string; n: number; per_1000: number; multi: number; unresolved: number }[];
  customers: CustomerRow[];
};
type Activation = {
  available: boolean;
  n_new: number;
  n_abnormal: number;
  rule: string;
  by_month: { activation_month: string; n: number; abnormal: number; abnormal_share: number; qoe: number; churn: number }[];
  reasons: Record<string, number>;
  customers: CustomerRow[];
};
type KpiSeries = { month: string; predicted: number; observed: number | null; lower: number; upper: number };
type CxKpis = { available: boolean; note: string; metrics: { metric: string; label: string; series: KpiSeries[]; gap_pct_last_month: number | null }[] };

function Stat({ label, value, sub }: { label: string; value: string; sub?: string }) {
  return (
    <div className="flex min-w-[10rem] flex-[1_1_10rem] flex-col gap-0.5 border-foreground/10 py-2.5 pr-4 [&:not(:first-child)]:border-l [&:not(:first-child)]:pl-4">
      <div className="text-muted-foreground text-xs">{label}</div>
      <div className="text-[1.375rem] leading-tight font-semibold tracking-[-0.02em] tabular-nums">{value}</div>
      {sub && <div className="text-muted-foreground text-xs">{sub}</div>}
    </div>
  );
}

function ComplaintsTab() {
  const f = useFilters();
  const q = useApi<Complaints>("/complaints", { gov: f.gov, product: f.product });
  const cols = useMemo(() => customerColumns({ withGov: true }), []);
  if (!q.data) return <Skeleton className="h-96 rounded-xl" />;
  if (!q.data.available) return <p className="text-muted-foreground text-sm">Les volumes de réclamations ne sont pas encore calculés.</p>;
  const d = q.data;
  const max = Math.max(...d.families.map((x) => x.per_1000), 1);
  return (
    <div className="flex flex-col gap-4">
      <div className="border-foreground/20 flex flex-wrap border-y">
        <Stat label="Clients" value={int(d.n_customers)} />
        <Stat label="Multi-réclamants" value={int(d.multi_complainants)} sub={d.definitions.multi} />
        <Stat label="Non résolus / réapparus" value={int(d.unresolved)} sub={d.definitions.unresolved} />
      </div>
      <div className="grid gap-4 lg:grid-cols-[1fr_1.4fr]">
        <Card className="shadow-none">
          <CardHeader>
            <CardTitle>Réclamations par famille</CardTitle>
            <CardDescription>Depuis janvier 2026, pour 1 000 clients.</CardDescription>
          </CardHeader>
          <CardContent className="flex flex-col gap-3">
            {d.families.map((x) => (
              <div key={x.family} className="flex flex-col gap-1">
                <div className="flex justify-between text-sm">
                  <span className="capitalize">{x.family}</span>
                  <span className="tabular-nums">
                    {num(x.per_1000, 0)} <span className="text-muted-foreground text-xs">· {int(x.volume)} appels</span>
                  </span>
                </div>
                <Progress value={(100 * x.per_1000) / max} className="h-1.5" />
              </div>
            ))}
          </CardContent>
        </Card>
        <Card className="shadow-none">
          <CardHeader>
            <CardTitle>Par gouvernorat</CardTitle>
                      </CardHeader>
          <CardContent className="max-h-72 overflow-y-auto">
            <table className="w-full text-sm">
              <thead className="bg-card sticky top-0">
                <tr className="text-muted-foreground border-b text-left text-xs">
                  <th className="py-2 font-medium">Gouvernorat</th>
                  <th className="py-2 text-right font-medium">Pour 1 000</th>
                  <th className="py-2 text-right font-medium">Multi-réclamants</th>
                  <th className="py-2 text-right font-medium">Non résolus</th>
                </tr>
              </thead>
              <tbody>
                {d.by_gov.map((g) => (
                  <tr key={g.gov_id} className="border-b last:border-0">
                    <td className="py-1.5">{g.gov_name}</td>
                    <td className="py-1.5 text-right tabular-nums">{num(g.per_1000, 0)}</td>
                    <td className="py-1.5 text-right tabular-nums">{int(g.multi)}</td>
                    <td className="py-1.5 text-right tabular-nums">{int(g.unresolved)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </CardContent>
        </Card>
      </div>
      <Card className="shadow-none">
        <CardHeader>
          <CardTitle>Clients qui réitèrent</CardTitle>
          <CardDescription>Multi-réclamants ou réclamations non résolues, classés par priorité.</CardDescription>
        </CardHeader>
        <CardContent>
          <Grid<CustomerRow> key={`${f.gov}-${f.product}`} data={d.customers} columns={cols} rowId={(r) => r.msisdn} filters={customerFilters(d.customers)} />
        </CardContent>
      </Card>
    </div>
  );
}

function ActivationTab() {
  const f = useFilters();
  const q = useApi<Activation>("/activation", { gov: f.gov, product: f.product });
  const cols = useMemo(() => customerColumns({ withGov: true }), []);
  if (!q.data) return <Skeleton className="h-96 rounded-xl" />;
  if (!q.data.available) return <p className="text-muted-foreground text-sm">Les indicateurs d&apos;activation ne sont pas encore calculés.</p>;
  const d = q.data;
  return (
    <div className="flex flex-col gap-4">
      <div className="border-foreground/20 flex flex-wrap border-y">
        <Stat label="Nouveaux clients (≤ 3 mois)" value={int(d.n_new)} />
        <Stat label="Démarrages anormaux" value={int(d.n_abnormal)} sub={pct(d.n_abnormal / Math.max(d.n_new, 1), 0) + " des nouveaux"} />
        {Object.entries(d.reasons).map(([k, v]) => (
          <Stat key={k} label={k} value={int(v)} />
        ))}
      </div>
      <p className="text-muted-foreground flex items-center gap-1.5 text-xs">
        <InfoIcon className="size-3.5" aria-hidden /> {d.rule}
      </p>
      <Card className="shadow-none">
        <CardHeader>
          <CardTitle>Par mois d&apos;activation</CardTitle>
        </CardHeader>
        <CardContent className="overflow-x-auto">
          <table className="w-full min-w-[520px] text-sm">
            <thead>
              <tr className="text-muted-foreground border-b text-left text-xs">
                <th className="py-2 font-medium">Mois</th>
                <th className="py-2 text-right font-medium">Activations</th>
                <th className="py-2 text-right font-medium">Démarrages anormaux</th>
                <th className="py-2 text-right font-medium">QoE moyenne</th>
                <th className="py-2 text-right font-medium">Risque de churn moyen</th>
              </tr>
            </thead>
            <tbody>
              {d.by_month.map((m) => (
                <tr key={m.activation_month} className="border-b last:border-0">
                  <td className="py-1.5">{new Date(`${m.activation_month}-01`).toLocaleDateString("fr-FR", { month: "long", year: "numeric" })}</td>
                  <td className="py-1.5 text-right tabular-nums">{int(m.n)}</td>
                  <td className="py-1.5 text-right tabular-nums">
                    {int(m.abnormal)} ({pct(m.abnormal_share, 0)})
                  </td>
                  <td className="py-1.5 text-right tabular-nums">{num(m.qoe, 1)}</td>
                  <td className="py-1.5 text-right tabular-nums">{pct(m.churn)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </CardContent>
      </Card>
      <Card className="shadow-none">
        <CardHeader>
          <CardTitle>Nouveaux clients à accompagner</CardTitle>
          <CardDescription>Démarrages anormaux, classés par priorité.</CardDescription>
        </CardHeader>
        <CardContent>
          <Grid<CustomerRow> key={`${f.gov}-${f.product}`} data={d.customers} columns={cols} rowId={(r) => r.msisdn} filters={customerFilters(d.customers)} />
        </CardContent>
      </Card>
    </div>
  );
}

const kpiConfig = {
  observed: { label: "Observé", color: "var(--chart-2)" },
  predicted: { label: "Prévu", color: "var(--chart-1)" },
  band: { label: "Intervalle", color: "var(--chart-1)" },
} satisfies ChartConfig;

function KpiTab() {
  const f = useFilters();
  const q = useApi<CxKpis>("/cx-kpis", { gov: f.gov, product: f.product });
  if (!q.data) return <Skeleton className="h-96 rounded-xl" />;
  if (!q.data.available) return <p className="text-muted-foreground text-sm">Les KPI prédictifs ne sont pas encore calculés.</p>;
  const mlabel = (m: string) => new Date(`${m}-01`).toLocaleDateString("fr-FR", { month: "short" });
  return (
    <div className="flex flex-col gap-4">
      <p className="text-muted-foreground flex items-center gap-1.5 text-xs">
        <InfoIcon className="size-3.5" aria-hidden /> {q.data.note}
      </p>
      <div className="grid gap-4 lg:grid-cols-3">
        {q.data.metrics.map((m) => (
          <Card key={m.metric} className="shadow-none">
            <CardHeader>
              <CardTitle className="text-sm">{m.label}</CardTitle>
              <CardDescription>
                {m.gap_pct_last_month == null
                  ? "Écart prévu / observé indisponible"
                  : `Écart observé / prévu le dernier mois : ${m.gap_pct_last_month > 0 ? "+" : ""}${num(m.gap_pct_last_month, 1)} %`}
              </CardDescription>
            </CardHeader>
            <CardContent>
              <ChartContainer config={kpiConfig} className="h-48 w-full">
                <ComposedChart data={m.series.map((p) => ({ ...p, band: [p.lower, p.upper] }))} margin={{ left: 0, right: 8, top: 4 }}>
                  <CartesianGrid vertical={false} />
                  <XAxis dataKey="month" tickFormatter={mlabel} tickLine={false} axisLine={false} fontSize={11} />
                  <YAxis tickLine={false} axisLine={false} width={36} fontSize={11} />
                  <Area dataKey="band" stroke="none" fill="var(--color-band)" fillOpacity={0.15} isAnimationActive={false} />
                  <Line dataKey="predicted" stroke="var(--color-predicted)" strokeDasharray="5 4" strokeWidth={2} dot={false} isAnimationActive={false} />
                  <Line dataKey="observed" stroke="var(--color-observed)" strokeWidth={2} dot={{ r: 2 }} isAnimationActive={false} connectNulls={false} />
                  <ChartTooltip content={<ChartTooltipContent labelFormatter={(v) => mlabel(String(v))} />} />
                </ComposedChart>
              </ChartContainer>
            </CardContent>
          </Card>
        ))}
      </div>
    </div>
  );
}

export default function SuiviPage() {
  const f = useFilters();
  const meta = useApi<Meta>("/meta");
  const tab = useSearchParams().get("tab") ?? "reclamations";
  return (
    <div className="flex flex-col gap-4">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold">Suivi client</h1>
          <p className="text-muted-foreground text-sm">Réclamations et réitérations, démarrage des nouveaux clients, et KPI CX prévus face aux observés.</p>
        </div>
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
      </div>
      <Tabs value={tab} onValueChange={(v) => f.set({ tab: v === "reclamations" ? null : v }, { push: true })}>
        <TabsList>
          <TabsTrigger value="reclamations">Réclamations</TabsTrigger>
          <TabsTrigger value="activation">Activation</TabsTrigger>
          <TabsTrigger value="kpi">KPI CX prédictifs</TabsTrigger>
        </TabsList>
        <TabsContent value="reclamations">
          <ComplaintsTab />
        </TabsContent>
        <TabsContent value="activation">
          <ActivationTab />
        </TabsContent>
        <TabsContent value="kpi">
          <KpiTab />
        </TabsContent>
      </Tabs>
    </div>
  );
}
