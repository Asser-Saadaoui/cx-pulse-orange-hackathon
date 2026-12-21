"use client";

import { Badge } from "@/components/ui/badge";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Skeleton } from "@/components/ui/skeleton";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { useApi } from "@/lib/api";
import { num, pct } from "@/lib/format";

type Metrics = {
  mock?: boolean;
  T1_churn?: { metric: string; validation: number; public_lb: number | null; baseline: number; test_period?: string; model?: string };
  T2_typology?: { metric: string; validation: number; public_lb: number | null; baseline: number; model?: string };
  T3_qoe?: { metric: string; pearson: number; spearman: number; public_lb: number | null };
};
type Formula = {
  mock?: boolean;
  description: string;
  components: { name: string; label: string; weight: number; applies_to: string; unit: string; good: number; bad: number; why: string }[];
};

function MetricCard({ title, task, main, mainLabel, rows }: { title: string; task: string; main: string; mainLabel: string; rows: [string, string][] }) {
  return (
    <Card className="shadow-none">
      <CardHeader>
        <CardTitle>{task}</CardTitle>
        <CardDescription>{title}</CardDescription>
      </CardHeader>
      <CardContent className="flex flex-col gap-3">
        <div>
          <div className="text-3xl font-semibold tabular-nums">{main}</div>
          <div className="text-muted-foreground text-xs">{mainLabel}</div>
        </div>
        <div className="flex flex-col gap-1 text-sm">
          {rows.map(([k, v]) => (
            <div key={k} className="flex justify-between">
              <span className="text-muted-foreground">{k}</span>
              <span className="tabular-nums">{v}</span>
            </div>
          ))}
        </div>
      </CardContent>
    </Card>
  );
}

type Rules = { thresholds: { high_churn: number; at_risk_top: number }; [k: string]: unknown };
type Calibration = {
  available: boolean;
  base_rate: number | null;
  mean_score: number | null;
  warning: string | null;
  n?: number;
  observed_rate?: number;
  predicted_rate?: number;
  brier?: number;
  at_risk?: { share: number; precision: number; recall: number; lift: number };
  deciles?: { d: number; n: number; predicted: number; observed: number }[];
};

const RULE_ROWS: [string, string][] = [
  ["at_risk", "Client à risque"],
  ["net", "Probabilité nette"],
  ["value", "Valeur"],
  ["priority", "Qui appeler d'abord"],
  ["site", "Quel site réparer d'abord"],
  ["segments", "Segments"],
  ["typology", "Motifs de contact"],
  ["qoe", "Expérience dégradée"],
];

/** Every app formula, read from the API so the page and the code never disagree. */
function RulesCard() {
  const r = useApi<Rules>("/rules");
  if (!r.data) return null;
  return (
    <Card className="shadow-none">
      <CardHeader>
        <CardTitle>Règles de l&apos;application</CardTitle>
        <CardDescription>Les formules appliquées par les pages Actions, Réseau, Carte et par l&apos;agent, avec les seuils du jour.</CardDescription>
      </CardHeader>
      <CardContent>
        <Table>
          <TableBody>
            {RULE_ROWS.map(([k, label]) => (
              <TableRow key={k}>
                <TableCell className="w-48 align-top font-medium">{label}</TableCell>
                <TableCell className="text-muted-foreground text-xs whitespace-normal">{String(r.data[k] ?? "—")}</TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      </CardContent>
    </Card>
  );
}

/** T1 calibration: the call list adds probabilities, so they must match observed churn. */
function CalibrationCard() {
  const k = useApi<Calibration>("/calibration");
  if (!k.data) return null;
  const d = k.data;
  return (
    <Card className="shadow-none">
      <CardHeader>
        <CardTitle>Calibration du churn (T1)</CardTitle>
        <CardDescription>
          {d.available
            ? `${(d.n ?? 0).toLocaleString("fr-FR")} clients dont octobre est connu (scores hors échantillon) : prévu ${pct(d.predicted_rate)}, observé ${pct(d.observed_rate)}, Brier ${num(d.brier, 4)}.`
            : `Étiquettes d'octobre non fournies. Score moyen ${pct(d.mean_score)} contre un taux de churn de ${pct(d.base_rate)}.`}
        </CardDescription>
      </CardHeader>
      <CardContent className="flex flex-col gap-3 text-sm">
        {d.warning && <p className="text-risk-high text-xs">{d.warning}</p>}
        {d.at_risk && (
          <p className="text-xs">
            Liste « à risque » ({pct(d.at_risk.share)} des clients) : précision {pct(d.at_risk.precision)}, rappel {pct(d.at_risk.recall)}, lift ×
            {num(d.at_risk.lift, 1)}.
          </p>
        )}
        {d.deciles && (
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead>Décile de score</TableHead>
                <TableHead className="text-right">Clients</TableHead>
                <TableHead className="text-right">Churn prévu</TableHead>
                <TableHead className="text-right">Churn observé</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {d.deciles.map((x) => (
                <TableRow key={x.d}>
                  <TableCell>{x.d}</TableCell>
                  <TableCell className="text-right tabular-nums">{x.n.toLocaleString("fr-FR")}</TableCell>
                  <TableCell className="text-right tabular-nums">{pct(x.predicted, 2)}</TableCell>
                  <TableCell className="text-right tabular-nums">{pct(x.observed, 2)}</TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        )}
      </CardContent>
    </Card>
  );
}

type Quality = { available?: boolean; sources: { source: string; rows: number; missing_pct: number; duplicates: number; join_rate_pct: number; note: string }[]; chain: string; customers_scored: number };

/** M1: volumes, missing values, duplicates and join rate per source. */
function QualityReport() {
  const q = useApi<Quality>("/quality");
  if (!q.data || q.data.available === false || !q.data.sources) return null;
  return (
    <Card className="shadow-none">
      <CardHeader>
        <CardTitle>Rapport qualité des données</CardTitle>
        <CardDescription>
          Jointure {q.data.chain} · {q.data.customers_scored.toLocaleString("fr-FR")} clients notés.
        </CardDescription>
      </CardHeader>
      <CardContent className="overflow-x-auto">
        <Table>
          <TableHeader>
            <TableRow>
              <TableHead>Source</TableHead>
              <TableHead className="text-right">Lignes</TableHead>
              <TableHead className="text-right">Manquants</TableHead>
              <TableHead className="text-right">Doublons</TableHead>
              <TableHead className="text-right">Taux de jointure</TableHead>
              <TableHead>Remarque</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {q.data.sources.map((r) => (
              <TableRow key={r.source}>
                <TableCell className="font-medium">{r.source}</TableCell>
                <TableCell className="text-right tabular-nums">{r.rows.toLocaleString("fr-FR")}</TableCell>
                <TableCell className="text-right tabular-nums">{num(r.missing_pct, 1)} %</TableCell>
                <TableCell className="text-right tabular-nums">{r.duplicates.toLocaleString("fr-FR")}</TableCell>
                <TableCell className={`text-right tabular-nums ${r.join_rate_pct < 97 ? "text-risk-mid" : ""}`}>{num(r.join_rate_pct, 1)} %</TableCell>
                <TableCell className="text-muted-foreground text-xs whitespace-normal">{r.note}</TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      </CardContent>
    </Card>
  );
}

export default function MethodePage() {
  const m = useApi<Metrics>("/models");
  const f = useApi<Formula>("/qoe-formula");
  const d = m.data;
  return (
    <div className="flex flex-col gap-4">
      <div className="flex items-center gap-2">
        <h1 className="text-xl font-semibold">Méthode & modèles</h1>
        {(d?.mock || f.data?.mock) && (
          <Badge variant="outline" className="border-amber-300 bg-amber-50 text-amber-800">
            Chiffres simulés : remplacés par les vrais résultats en fin de compétition
          </Badge>
        )}
      </div>
      {!d ? (
        <Skeleton className="h-48" />
      ) : (
        <div className="grid gap-4 md:grid-cols-3">
          {d.T1_churn && (
            <MetricCard
              task="T1 · Churn d'octobre"
              title={d.T1_churn.model ?? "Modèle de churn"}
              main={num(d.T1_churn.validation, 3)}
              mainLabel={`${d.T1_churn.metric} en validation`}
              rows={[
                ["Classement public", d.T1_churn.public_lb == null ? "—" : num(d.T1_churn.public_lb, 3)],
                ["Référence (taux de churn)", pct(d.T1_churn.baseline)],
                ["Période test", d.T1_churn.test_period ?? "—"],
              ]}
            />
          )}
          {d.T2_typology && (
            <MetricCard
              task="T2 · Typologie du contact"
              title={d.T2_typology.model ?? "Modèle de typologie"}
              main={num(d.T2_typology.validation, 3)}
              mainLabel={`${d.T2_typology.metric} en validation`}
              rows={[
                ["Classement public", d.T2_typology.public_lb == null ? "—" : num(d.T2_typology.public_lb, 3)],
                ["Référence « toujours RET632 »", num(d.T2_typology.baseline, 4)],
              ]}
            />
          )}
          {d.T3_qoe && (
            <MetricCard
              task="T3 · Score QoE (formule, sans ML)"
              title="Corrélation avec le churn de novembre"
              main={num(d.T3_qoe.pearson, 3)}
              mainLabel="Pearson (linéaire)"
              rows={[
                ["Spearman (rangs)", num(d.T3_qoe.spearman, 3)],
                ["Classement public", d.T3_qoe.public_lb == null ? "—" : num(d.T3_qoe.public_lb, 3)],
              ]}
            />
          )}
        </div>
      )}
      <div className="grid gap-4 lg:grid-cols-2">
        <Card className="shadow-none">
          <CardHeader>
            <CardTitle>Score client global</CardTitle>
            <CardDescription>Score sur 100 imposé par le cahier des charges ; 100 = meilleure expérience.</CardDescription>
          </CardHeader>
          <CardContent className="flex flex-col gap-2 text-sm">
            <p className="font-mono text-xs">global = 0,4 × comportement + 0,2 × QoS + 0,4 × QoE</p>
            <p className="text-muted-foreground text-xs">
              Grille : ≥ 90 très bonne · 80–90 satisfaisante · 65–80 dégradée · 50–65 fortement dégradée · &lt; 50 critique. Seuil d&apos;action : 65.
              La carte « Score global » montre la part de clients sous 65 (&lt; 10 % · 10–20 % · 20–35 % · ≥ 35 %). Sans donnée : « non évalué ».
            </p>
          </CardContent>
        </Card>
        <Card className="shadow-none">
          <CardHeader>
            <CardTitle>Définition du churn</CardTitle>
            <CardDescription>Celle des organisateurs (T1 et T3).</CardDescription>
          </CardHeader>
          <CardContent className="text-muted-foreground flex flex-col gap-2 text-xs">
            <p>
              <span className="text-foreground font-medium">Mobile :</span> ligne inactive dans le mois (<span className="font-mono">churn_mobile = 1</span>).{" "}
              <span className="text-foreground font-medium">Maxbox :</span> box suspendue dans le mois (<span className="font-mono">churn_max = 1</span>).
            </p>
            <p>
              C&apos;est un événement mensuel et réversible : environ la moitié des churners mobile redeviennent actifs le mois suivant (note des
              organisateurs) ; la probabilité nette retire ces retours. Client « à risque » dans l&apos;application : les 5 % de probabilités les plus hautes.
            </p>
          </CardContent>
        </Card>
      </div>
      <RulesCard />
      <CalibrationCard />
      <QualityReport />
      <Card>
        <CardHeader>
          <CardTitle>Formule du score QoE</CardTitle>
          <CardDescription>{f.data?.description}</CardDescription>
        </CardHeader>
        <CardContent>
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead>Paramètre</TableHead>
                <TableHead className="text-right">Poids</TableHead>
                <TableHead>S&apos;applique à</TableHead>
                <TableHead className="text-right">Bon (100)</TableHead>
                <TableHead className="text-right">Mauvais (0)</TableHead>
                <TableHead>Pourquoi</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {f.data?.components.map((c) => (
                <TableRow key={c.name}>
                  <TableCell className="font-medium">{c.label}</TableCell>
                  <TableCell className="text-right tabular-nums">{pct(c.weight, 0)}</TableCell>
                  <TableCell>{c.applies_to === "all" ? "tous" : c.applies_to}</TableCell>
                  <TableCell className="text-right tabular-nums">
                    {num(c.good, 1)} {c.unit}
                  </TableCell>
                  <TableCell className="text-right tabular-nums">
                    {num(c.bad, 1)} {c.unit}
                  </TableCell>
                  <TableCell className="text-muted-foreground max-w-md text-xs whitespace-normal">{c.why}</TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
          <p className="text-muted-foreground mt-3 text-xs">
            Une association n&apos;est pas une causalité. Aucun chiffre de prévision n&apos;est présenté comme certain.
          </p>
        </CardContent>
      </Card>
    </div>
  );
}
