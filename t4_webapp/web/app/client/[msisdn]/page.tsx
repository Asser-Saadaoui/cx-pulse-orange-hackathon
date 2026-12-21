"use client";

import { ArrowLeftIcon, MapPinIcon, RadioTowerIcon } from "lucide-react";
import Link from "next/link";
import { use } from "react";

import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Progress } from "@/components/ui/progress";
import { Skeleton } from "@/components/ui/skeleton";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { SalesCard } from "@/components/customer/sales-card";
import { RiskValue } from "@/components/links";
import { useApi, type CustomerDetail } from "@/lib/api";
import { useBack } from "@/lib/nav-history";
import { useFilters } from "@/lib/use-filters";
import { gradeColor, int, num, pct } from "@/lib/format";


function TaskTag({ children }: { children: React.ReactNode }) {
  // the task tags help the jury; advisers only see them on hover
  return (
    <span className="bg-muted text-muted-foreground rounded px-1.5 py-0.5 font-mono text-[11px] font-normal opacity-0 transition-opacity group-hover/card:opacity-100">
      {children}
    </span>
  );
}

/** Output 1 of the cahier: global score /100 = 0,4 behaviour + 0,2 QoS + 0,4 QoE, with QoE per usage. */
function GlobalScore({ c }: { c: CustomerDetail }) {
  if (c.score_global == null) return null;
  const parts = [
    { label: "Comportement", v: c.score_behaviour, w: 0.4, hint: "usage, recharges, valeur, crédit SOS" },
    { label: "Réseau (QoS)", v: c.score_qos, w: 0.2, hint: "état du site principal" },
    { label: "Expérience (QoE)", v: c.qoe_score, w: 0.4, hint: "qualité vécue, SmartCare" },
  ];
  const usage = [
    { label: "Voix", v: c.qoe_voice },
    { label: "Navigation", v: c.qoe_web },
    { label: "Vidéo", v: c.qoe_video },
  ];
  const grade = c.score_global >= 90 ? "Très bonne" : c.score_global >= 80 ? "Satisfaisante" : c.score_global >= 65 ? "Dégradée" : c.score_global >= 50 ? "Fortement dégradée" : "Critique";
  const d = c.score_global_prev != null ? c.score_global - c.score_global_prev : null;
  return (
    <Card className="gap-3 shadow-none">
      <CardHeader className="flex flex-wrap items-baseline justify-between gap-3">
        <CardTitle>Score client global</CardTitle>
        <div className="flex items-baseline gap-2">
          <span className="text-3xl font-semibold tabular-nums">{num(c.score_global, 0)}</span>
          <span className="text-muted-foreground">/100</span>
          <Badge className={gradeColor(grade)}>{grade}</Badge>
          {d != null && Math.abs(d) >= 0.5 && (
            <span className={`text-xs ${d < 0 ? "text-risk-high" : "text-risk-low"}`}>
              {d < 0 ? "▼" : "▲"} {num(Math.abs(d), 1)} pts vs octobre
            </span>
          )}
        </div>
      </CardHeader>
      <CardContent className="grid gap-4 md:grid-cols-[2fr_1fr]">
        <div className="grid gap-3 sm:grid-cols-3">
          {parts.map((p) => (
            <div key={p.label} className="flex flex-col gap-1">
              <div className="flex justify-between text-xs">
                <span>
                  {p.label} <span className="text-muted-foreground">× {num(p.w, 1)}</span>
                </span>
                <span className="tabular-nums">{p.v == null ? "n.é." : num(p.v, 0)}</span>
              </div>
              <Progress value={p.v ?? 0} className="h-1.5" />
              <span className="text-muted-foreground text-[11px]">{p.hint}</span>
            </div>
          ))}
        </div>
        <div className="flex flex-col gap-1 text-xs">
          <span className="font-medium">QoE par usage</span>
          {usage.map((u) => (
            <div key={u.label} className="flex justify-between">
              <span>{u.label}</span>
              <span className="tabular-nums">{u.v == null ? "n.é." : `${num(u.v, 0)}/100`}</span>
            </div>
          ))}
        </div>
      </CardContent>
    </Card>
  );
}

export default function ClientPage({ params }: { params: Promise<{ msisdn: string }> }) {
  const { msisdn } = use(params);
  const q = useApi<CustomerDetail>(`/customer/${decodeURIComponent(msisdn)}`);
  const { carry } = useFilters();
  const back = useBack(carry("/client"));

  if (q.isError)
    return (
      <Card>
        <CardHeader>
          <CardTitle>Client introuvable</CardTitle>
          <CardDescription className="font-mono">{decodeURIComponent(msisdn)}</CardDescription>
        </CardHeader>
        <CardContent>
          <Button asChild variant="outline">
            <Link href="/client">
              <ArrowLeftIcon /> Retour
            </Link>
          </Button>
        </CardContent>
      </Card>
    );
  const c = q.data;
  if (!c)
    return (
      <div className="grid gap-4 lg:grid-cols-3">
        {[0, 1, 2].map((i) => (
          <Skeleton key={i} className="h-72" />
        ))}
      </div>
    );

  const losses = c.qoe_components.filter((x) => x.loss > 0.05).map((x) => ({ label: x.label, loss: x.loss }));
  const maxLoss = Math.max(...losses.map((l) => l.loss), 0.01);
  const maxEffect = Math.max(...c.churn_top_reasons.map((r) => Math.abs(r.effect)), 0.01);

  return (
    <div className="flex flex-col gap-4">
      {/* header */}
      <div className="flex flex-wrap items-end justify-between gap-x-6 gap-y-2">
        <div className="flex min-w-0 flex-col gap-1">
          <div className="flex items-center gap-2">
            <Button variant="ghost" size="icon-sm" aria-label="Retour" onClick={back}>
              <ArrowLeftIcon />
            </Button>
            <h1 className="truncate font-mono text-xl font-semibold">{c.msisdn}</h1>
            <Badge variant="outline">{c.segment}</Badge>
          </div>
          <p className="text-muted-foreground text-sm">
            <span className="capitalize">{c.product}</span> · {c.offer_name} ({c.type_offre.toLowerCase()}) · {c.prgname} · client
            depuis {c.life_time} mois · valeur P{Math.round(100 * c.value_pct)}
          </p>
        </div>
        <Link
          href={carry("/", { gov: c.gov_id, site: c.site })}
          className="text-brand-ink flex items-center gap-1 text-sm underline-offset-2 hover:underline"
        >
          <MapPinIcon className="size-4" aria-hidden /> {c.site} · {c.deleg_name}, {c.gouvernorat}
        </Link>
      </div>

      <SalesCard msisdn={c.msisdn} />

      <GlobalScore c={c} />

      <div className="grid gap-4 lg:grid-cols-3">
        {/* T1 */}
        <Card>
          <CardHeader>
            <CardTitle className="flex items-center justify-between text-sm font-medium">
              Risque de churn en octobre <TaskTag>T1</TaskTag>
            </CardTitle>
            <RiskValue value={c.churn_score} className="text-4xl font-semibold" />
            <CardDescription>Top {num(c.churn_rank_top_pct, 1)} % des clients les plus à risque</CardDescription>
          </CardHeader>
          <CardContent className="flex flex-col gap-2">
            <span className="text-sm font-medium">Pourquoi</span>
            {c.churn_top_reasons.map((r) => (
              <div key={r.feature} className="flex flex-col gap-1">
                <div className="flex justify-between text-xs">
                  <span>
                    {r.feature} <span className="text-muted-foreground">({r.value})</span>
                  </span>
                  <span className={r.effect > 0 ? "text-risk-high" : "text-risk-low"}>{r.effect > 0 ? "↑ risque" : "↓ risque"}</span>
                </div>
                <div className="bg-muted h-1.5 overflow-hidden rounded-full">
                  <div
                    className={`h-full rounded-full ${r.effect > 0 ? "bg-risk-high" : "bg-risk-low"}`}
                    style={{ width: `${(100 * Math.abs(r.effect)) / maxEffect}%` }}
                  />
                </div>
              </div>
            ))}
            <p className="text-muted-foreground mt-1 text-[11px]">Contributions du modèle (association, pas causalité).</p>
          </CardContent>
        </Card>

        {/* T2 */}
        <Card>
          <CardHeader>
            <CardTitle className="flex items-center justify-between text-sm font-medium">
              Prochain motif de contact probable <TaskTag>T2</TaskTag>
            </CardTitle>
            <div className="text-xl font-semibold">
              <span className="font-mono">{c.next_typology}</span> · {c.next_typology_label}
            </div>
            <CardDescription>
              {int(c.n_contacts_90d)} contact(s) sur 90 j
              {c.last_typology ? `, dernier : ${c.last_typology}` : ""}
            </CardDescription>
          </CardHeader>
          <CardContent className="flex flex-col gap-3">
            {c.next_typology_top3.map((t) => (
              <div key={t.code} className="flex flex-col gap-1">
                <div className="flex justify-between text-xs">
                  <span>
                    <span className="font-mono font-medium">{t.code}</span> · {t.label}
                  </span>
                  <span className="tabular-nums">{pct(t.proba, 0)}</span>
                </div>
                <Progress value={100 * t.proba} className="h-1.5" />
              </div>
            ))}
          </CardContent>
        </Card>

        {/* T3 */}
        <Card>
          <CardHeader>
            <CardTitle className="flex items-center justify-between text-sm font-medium">
              Score QoE <TaskTag>T3</TaskTag>
            </CardTitle>
            <div className="flex items-baseline gap-2">
              <span className="text-4xl font-semibold tabular-nums">{num(c.qoe_score, 0)}</span>
              <span className="text-muted-foreground">/100</span>
              <Badge className={gradeColor(c.grade)}>{c.grade}</Badge>
            </div>
            <CardDescription>Ce qui tire le score vers le bas, en points perdus</CardDescription>
          </CardHeader>
          <CardContent>
            <ul className="flex flex-col gap-2" aria-label="Points perdus par paramètre">
              {losses.map((l) => (
                <li key={l.label} className="flex flex-col gap-1">
                  <div className="flex justify-between gap-2 text-xs">
                    <span className="leading-tight">{l.label}</span>
                    <span className="text-muted-foreground shrink-0 tabular-nums">−{num(l.loss, 1)}</span>
                  </div>
                  <span className="bg-foreground/10 h-1 overflow-hidden rounded-[1px]">
                    <span className="bg-foreground/70 block h-full rounded-[1px]" style={{ width: `${(100 * l.loss) / maxLoss}%` }} />
                  </span>
                </li>
              ))}
            </ul>
            <Link href="/methode" className="text-brand-ink mt-3 inline-block text-xs underline-offset-2 hover:underline">
              Voir la formule
            </Link>
          </CardContent>
        </Card>
      </div>

      <div className="grid gap-4 lg:grid-cols-[2fr_1fr]">
        <Card>
          <CardHeader>
            <CardTitle>Paramètres de la QoE</CardTitle>
            <CardDescription>Valeur mesurée, sous-score 0–100 et poids de chaque paramètre dans la formule.</CardDescription>
          </CardHeader>
          <CardContent>
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead>Paramètre</TableHead>
                  <TableHead className="text-right">Valeur</TableHead>
                  <TableHead className="text-right">Sous-score</TableHead>
                  <TableHead className="text-right">Poids</TableHead>
                  <TableHead className="text-right">Points gagnés</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {c.qoe_components.map((x) => (
                  <TableRow key={x.component}>
                    <TableCell>{x.label}</TableCell>
                    <TableCell className="text-right tabular-nums">
                      {num(x.raw_value, 1)} {x.unit}
                    </TableCell>
                    <TableCell className="text-right tabular-nums">{num(x.subscore, 0)}</TableCell>
                    <TableCell className="text-right tabular-nums">{pct(x.weight, 0)}</TableCell>
                    <TableCell className="text-right font-medium tabular-nums">{num(x.contribution, 1)}</TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          </CardContent>
        </Card>
        {c.site_info && (
          <Card>
            <CardHeader>
              <CardTitle className="flex items-center gap-2">
                <RadioTowerIcon className="size-4" aria-hidden />
                Site principal <span className="font-mono">{c.site_info.site}</span>
              </CardTitle>
            </CardHeader>
            <CardContent className="grid grid-cols-2 gap-3 text-sm">
              <div>
                <div className="text-muted-foreground text-xs">Zone</div>
                {c.site_info.deleg_name}, {c.site_info.gov_name}
              </div>
              <div>
                <div className="text-muted-foreground text-xs">Technologies</div>
                {c.site_info.technologies}
              </div>
              <div>
                <div className="text-muted-foreground text-xs">Heures chargées dégradées</div>
                {pct(c.site_info.degradation_rate)}
              </div>
              <div>
                <div className="text-muted-foreground text-xs">Incidents (30 j)</div>
                {c.site_info.incidents_30d} · {int(c.site_info.incident_minutes_30d)} min
              </div>
              <div className="col-span-2">
                <div className="text-muted-foreground text-xs">Cause principale (RCA)</div>
                {c.site_info.top_rca}
              </div>
            </CardContent>
          </Card>
        )}
      </div>
    </div>
  );
}
