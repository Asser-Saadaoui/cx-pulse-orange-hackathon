"use client";

import { DownloadIcon } from "lucide-react";
import { useSearchParams } from "next/navigation";
import { useMemo } from "react";

import { UserActionsCard } from "@/components/actions/user-actions";
import { customerColumns, customerFilters } from "@/components/customer-columns";
import { facet, numberField, selectField, textField, type TableFilters } from "@/components/table-filters";
import { RiskValue, SiteLink } from "@/components/links";
import { Grid, header, type Col } from "@/components/grid";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { useApi, type CustomerRow, type Meta } from "@/lib/api";
import { int, num, pct } from "@/lib/format";
import { useFilters } from "@/lib/use-filters";

type SiteRow = {
  rank: number;
  site: string;
  gov_name: string;
  deleg_name: string;
  n_customers: number;
  n_high_churn: number;
  value_at_stake: number;
  score_qos: number | null;
  recurrence_weeks: number | null;
  degradation_rate: number;
  incidents_30d: number;
  incident_minutes_30d: number;
  top_rca: string;
  top_typology: string;
  priority: number;
  action: string;
};

type SegRow = {
  segment: string;
  n_customers: number;
  share_high_churn: number;
  mean_qoe: number;
  top_typology: string;
  mean_value_pct: number;
  expected_churners: number;
  value_at_risk: number;
  campaign: string;
};

function Rule({ text }: { text: string }) {
  return (
    <p className="text-muted-foreground text-xs">
      <span className="text-foreground font-medium">Règle</span> · {text}
    </p>
  );
}

export default function ActionsPage() {
  const f = useFilters();
  const meta = useApi<Meta>("/meta");
  // gouvernorat and tab live in the URL: bookmarkable, undone with Back
  const tab = useSearchParams().get("tab") ?? "customers";
  const g = f.gov;
  const canDownload = meta.data?.allow_download ?? false;

  const cust = useApi<{ rule: string; rows: CustomerRow[]; expected_churners: number }>("/actions/customers", {
    gov: g,
    product: f.product,
    segment: f.segment,
    n: 500,
  });
  const sites = useApi<{ rule: string; rows: SiteRow[] }>("/actions/sites", { gov: g, n: 200, period: f.period === "month" ? null : f.period });
  const segs = useApi<{ rule: string; rows: SegRow[] }>("/actions/segments", { gov: g, product: f.product });

  const custCols = useMemo(() => customerColumns({ withRank: true, withGov: true }), []);
  const custFilters = useMemo(() => customerFilters(cust.data?.rows ?? []), [cust.data]);
  const siteCols = useMemo<Col<SiteRow>[]>(
    () => [
      { accessorKey: "rank", header: header("#"), size: 50 },
      {
        accessorKey: "site",
        header: header("Site"),
        size: 110,
        cell: ({ row }) => <SiteLink site={row.original.site} />,
      },
      {
        accessorKey: "deleg_name",
        header: header("Zone"),
        size: 170,
        cell: ({ row }) => (
          <span className="text-xs">
            {row.original.deleg_name}, {row.original.gov_name}
          </span>
        ),
      },
      { accessorKey: "n_customers", header: header("Clients"), size: 80 },
      {
        accessorKey: "n_high_churn",
        header: header("À risque", "Clients de ce site parmi les 5 % de probabilités de churn les plus hautes du pays."),
        size: 110,
        cell: (i) => <span className="font-medium tabular-nums">{i.getValue() as number}</span>,
      },
      {
        accessorKey: "value_at_stake",
        header: header("Valeur en jeu", "Somme, sur les clients du site avec QoE < 65, de probabilité nette × rang de valeur : les départs qu'une réparation peut éviter, pondérés par la valeur."),
        size: 125,
        cell: (i) => num(i.getValue() as number, 2),
      },
      { accessorKey: "score_qos", header: header("QoS", "Score réseau du site sur 100. La priorité utilise 1 − QoS/100."), size: 80, cell: (i) => num(i.getValue() as number | null, 0) },
      { accessorKey: "recurrence_weeks", header: header("Récurrence", "Semaines d'affilée où le site est dégradé. La priorité est multipliée par 1 + semaines / 4."), size: 110, cell: (i) => (i.getValue() == null ? "n.é." : `${i.getValue() as number} sem.`) },
      { accessorKey: "degradation_rate", header: header("H. dégradées", "Part des heures chargées où le site est dégradé (KPI radio horaires)."), size: 130, cell: (i) => pct(i.getValue() as number, 0) },
      {
        accessorKey: "incidents_30d",
        header: header("Incidents 30 j"),
        size: 110,
        cell: ({ row }) => `${row.original.incidents_30d} · ${int(row.original.incident_minutes_30d)} min`,
      },
      { accessorKey: "top_rca", header: header("Cause", "Cause principale de la dégradation (RCA : analyse de cause racine des KPI radio)."), size: 135, cell: (i) => <span>{i.getValue() as string}</span> },
      { accessorKey: "priority", header: header("Priorité", "Valeur en jeu × (1 − QoS/100) × (1 + récurrence / 4). Même règle que le plan curatif de la page Réseau. Plus haut = réparer plus tôt."), size: 110, cell: (i) => <span className="font-semibold">{num(i.getValue() as number, 2)}</span> },
      { accessorKey: "action", header: header("Action recommandée"), size: 240, cell: (i) => <span className="text-xs">{i.getValue() as string}</span> },
    ],
    [],
  );
  const siteFilters = useMemo<TableFilters<SiteRow>>(() => {
    const r = sites.data?.rows ?? [];
    return {
      fields: [
        textField("site", "Site", "Zxx_####"),
        selectField("gov_name", "Gouvernorat", facet(r, (x) => x.gov_name)),
        selectField("deleg_name", "Délégation", facet(r, (x) => x.deleg_name)),
        selectField("top_rca", "Cause", facet(r, (x) => x.top_rca)),
        selectField("top_typology", "Motif dominant", facet(r, (x) => x.top_typology)),
        numberField("n_customers", "Clients"),
        numberField("n_high_churn", "Clients à risque"),
        numberField("value_at_stake", "Valeur en jeu"),
        numberField("score_qos", "QoS"),
        numberField("recurrence_weeks", "Récurrence (semaines)"),
        numberField("degradation", "Heures dégradées (%)"),
        numberField("incidents_30d", "Incidents 30 j"),
        numberField("priority", "Priorité"),
        selectField("action", "Action recommandée", facet(r, (x) => x.action)),
      ],
      accessors: { degradation: (x) => 100 * x.degradation_rate },
    };
  }, [sites.data]);
  const segFilters = useMemo<TableFilters<SegRow>>(() => {
    const r = segs.data?.rows ?? [];
    return {
      fields: [
        selectField("segment", "Segment", facet(r, (x) => x.segment)),
        selectField("top_typology", "Motif dominant", facet(r, (x) => x.top_typology)),
        numberField("n_customers", "Clients"),
        numberField("risk", "À risque (%)"),
        numberField("expected_churners", "Churners attendus"),
        numberField("value_at_risk", "Valeur en jeu"),
        numberField("mean_qoe", "QoE moyenne"),
      ],
      accessors: { risk: (x) => 100 * x.share_high_churn },
    };
  }, [segs.data]);
  const segCols = useMemo<Col<SegRow>[]>(
    () => [
      { accessorKey: "segment", header: header("Segment"), size: 150, cell: (i) => <span>{i.getValue() as string}</span> },
      { accessorKey: "n_customers", header: header("Clients"), size: 90, cell: (i) => int(i.getValue() as number) },
      {
        accessorKey: "share_high_churn",
        header: header("À risque"),
        size: 90,
        cell: (i) => <RiskValue value={i.getValue() as number} />,
      },
      { accessorKey: "value_at_risk", header: header("Valeur en jeu", "Somme de probabilité nette × rang de valeur : l'ordre des segments."), size: 125, cell: (i) => <span className="font-semibold">{num(i.getValue() as number, 0)}</span> },
      { accessorKey: "expected_churners", header: header("Churners attendus", "Somme des probabilités de churn : nombre de départs attendus si rien n'est fait. Un résultat : aucun segment n'est défini par le score de churn."), size: 155, cell: (i) => num(i.getValue() as number, 0) },
      { accessorKey: "mean_qoe", header: header("QoE moy."), size: 90, cell: (i) => num(i.getValue() as number, 1) },
      { accessorKey: "mean_value_pct", header: header("Valeur moy.", "Rang de valeur moyen (P0–P100). Les montants réels sont masqués."), size: 120, cell: (i) => `P${Math.round(100 * (i.getValue() as number))}` },
      { accessorKey: "top_typology", header: header("Motif dominant"), size: 120, cell: (i) => <span className="font-mono text-xs">{i.getValue() as string}</span> },
      { accessorKey: "campaign", header: header("Campagne proposée"), size: 320, cell: (i) => <span className="text-xs">{i.getValue() as string}</span> },
    ],
    [],
  );

  const downloadHref = (kind: "customers" | "sites") =>
    `/api/export/download?kind=${kind}${g ? `&gov=${encodeURIComponent(g)}` : ""}&n=500`;

  return (
    <div className="flex flex-col gap-4">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold">Actions</h1>
          <p className="text-muted-foreground text-sm">Qui appeler, quels sites réparer, quel segment cibler : chaque liste montre sa règle et ses chiffres.</p>
        </div>
        <Select value={g ?? "all"} onValueChange={(v) => f.set({ gov: v === "all" ? null : v }, { push: true })}>
          <SelectTrigger className="w-52" aria-label="Gouvernorat">
            <SelectValue placeholder="Gouvernorat" />
          </SelectTrigger>
          <SelectContent>
            <SelectItem value="all">Toute la Tunisie</SelectItem>
            {meta.data?.gouvernorats.map((x) => (
              <SelectItem key={x.id} value={x.id}>
                {x.name}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
      </div>

      <Tabs value={tab} onValueChange={(v) => f.set({ tab: v }, { push: true })}>
        <TabsList>
          <TabsTrigger value="customers">Qui appeler en premier</TabsTrigger>
          <TabsTrigger value="sites">Quels sites réparer</TabsTrigger>
          <TabsTrigger value="segments">Quel segment cibler</TabsTrigger>
          <TabsTrigger value="suivi">Actions créées</TabsTrigger>
        </TabsList>

        <TabsContent value="customers">
          <Card>
            <CardHeader>
              <CardTitle>Liste d&apos;appels</CardTitle>
              <CardDescription>
                500 premiers clients
                {cust.data && <> · ≈{num(cust.data.expected_churners, 0)} churners attendus dans cette liste (somme des probabilités)</>}.
              </CardDescription>
            </CardHeader>
            <CardContent className="flex flex-col gap-3">
              <div className="flex flex-wrap items-center gap-2">
                {cust.data && <Rule text={cust.data.rule} />}
                {canDownload && (
                  <Button asChild variant="outline" size="sm" className="ml-auto">
                    <a href={downloadHref("customers")} download>
                      <DownloadIcon /> Télécharger la liste (CSV)
                    </a>
                  </Button>
                )}
              </div>
              <Grid<CustomerRow>
                key={`c-${g}-${f.product}-${f.segment}`}
                data={cust.data?.rows ?? []}
                columns={custCols}
                filters={custFilters}
                rowId={(r) => r.msisdn}
                loading={cust.isLoading}
                pageSize={25}
              />
            </CardContent>
          </Card>
        </TabsContent>

        <TabsContent value="sites">
          <Card>
            <CardHeader>
              <CardTitle>Sites à réparer en premier</CardTitle>
              <CardDescription>Classés par la valeur que la réparation peut sauver : clients mal servis, gravité réseau et récurrence.</CardDescription>
            </CardHeader>
            <CardContent className="flex flex-col gap-3">
              <div className="flex flex-wrap items-center gap-2">
                {sites.data && <Rule text={sites.data.rule} />}
                {(f.product !== "all" || f.segment !== "all") && (
                  <span className="text-muted-foreground text-xs">
                    Les filtres produit et segment ne s&apos;appliquent pas ici : un site sert tous ses clients.
                  </span>
                )}
                {canDownload && (
                  <Button asChild variant="outline" size="sm" className="ml-auto">
                    <a href={downloadHref("sites")} download>
                      <DownloadIcon /> Télécharger la liste (CSV)
                    </a>
                  </Button>
                )}
              </div>
              <Grid<SiteRow>
                filters={siteFilters}
                key={`s-${g}`}
                data={sites.data?.rows ?? []}
                columns={siteCols}
                rowId={(r) => r.site}
                loading={sites.isLoading}
                pageSize={25}
              />
            </CardContent>
          </Card>
        </TabsContent>

        <TabsContent value="segments">
          <Card>
            <CardHeader>
              <CardTitle>Segments à cibler</CardTitle>
              <CardDescription>{segs.data?.rule}</CardDescription>
            </CardHeader>
            <CardContent>
              <Grid<SegRow>
                filters={segFilters}
                key={`g-${g}-${f.product}`}
                data={segs.data?.rows ?? []}
                columns={segCols}
                rowId={(r) => r.segment}
                loading={segs.isLoading}
              />
            </CardContent>
          </Card>
        </TabsContent>
        <TabsContent value="suivi">
          <UserActionsCard />
        </TabsContent>
      </Tabs>
    </div>
  );
}
