"use client";

import { header, type Col } from "@/components/grid";
import { CustomerLink, RiskValue } from "@/components/links";
import { facet, numberField, selectField, textField, type TableFilters } from "@/components/table-filters";
import type { CustomerRow } from "@/lib/api";
import { num } from "@/lib/format";

export function customerColumns(opts: { withRank?: boolean; withGov?: boolean } = {}): Col<CustomerRow>[] {
  const cols: Col<CustomerRow>[] = [];
  if (opts.withRank)
    cols.push({ accessorKey: "rank", header: header("#"), size: 50, cell: (i) => <span className="tabular-nums">{i.getValue() as number}</span> });
  cols.push(
    {
      accessorKey: "msisdn",
      header: header("Client (jeton)"),
      size: 170,
      cell: ({ row }) => <CustomerLink msisdn={row.original.msisdn} />,
    },
    {
      accessorKey: "product",
      header: header("Produit"),
      size: 90,
      cell: ({ row }) => (
        <div className="flex flex-col">
          <span className="capitalize">{row.original.product}</span>
          <span className="text-muted-foreground text-[11px]">{row.original.offer_name}</span>
        </div>
      ),
    },
    { accessorKey: "segment", header: header("Segment"), size: 120, cell: (i) => <span>{i.getValue() as string}</span> },
  );
  if (opts.withGov) cols.push({ accessorKey: "gouvernorat", header: header("Gouvernorat"), size: 110 });
  cols.push(
    {
      accessorKey: "churn_score",
      header: header("Risque churn", "Probabilité que le client parte en octobre (modèle T1). À risque : les 5 % de probabilités les plus hautes."),
      size: 135,
      cell: (i) => <RiskValue value={i.getValue() as number} />,
    },
    {
      accessorKey: "qoe_score",
      header: header("QoE", "Qualité vécue sur 100 (formule T3). Sous 65 : expérience fortement dégradée (seuil du cahier), sous 50 : critique. « n.é. » = non évalué."),
      size: 90,
      cell: (i) => <span className="tabular-nums">{num(i.getValue() as number, 0)}</span>,
    },
    {
      accessorKey: "value_pct",
      header: header("Valeur", "Rang de valeur dans son produit : P100 = le plus rentable, P50 = médiane. Maxbox : palier d'offre puis ancienneté (revenu absent). Montants masqués."),
      size: 100,
      cell: (i) => <span className="tabular-nums">P{Math.round(100 * (i.getValue() as number))}</span>,
    },
    {
      accessorKey: "next_typology",
      header: header("Motif probable", "Raison la plus probable de son prochain appel (modèle T2). RET = technique, REC = commercial, RES = résiliation."),
      size: 175,
      cell: ({ row }) => (
        <span className="text-xs">
          <span className="font-mono font-medium">{row.original.next_typology}</span> · {row.original.next_typology_label}
        </span>
      ),
    },
    {
      accessorKey: "priority",
      header: header("Priorité", "Probabilité nette × rang de valeur × (1 + G), × 100. G = 1 si QoE < 50, 0,5 si 50–65, 0 sinon : une mauvaise expérience qu'on peut réparer rend l'appel plus utile."),
      size: 105,
      cell: (i) => <span className="font-semibold tabular-nums">{num(100 * (i.getValue() as number), 1)}</span>,
    },
    { accessorKey: "action", header: header("Action recommandée"), size: 260, cell: (i) => <span className="text-xs">{i.getValue() as string}</span> },
  );
  return cols;
}

/** Filters for every customer table: built from the rows, so options and counts match what is listed. */
export function customerFilters(rows: CustomerRow[]): TableFilters<CustomerRow> {
  return {
    fields: [
      textField("msisdn", "Client (jeton)", "MSI_…"),
      selectField("product", "Produit", facet(rows, (r) => r.product, (v) => (v === "maxbox" ? "Maxbox" : "Mobile"))),
      selectField("offer_name", "Offre", facet(rows, (r) => r.offer_name)),
      selectField("segment", "Segment", facet(rows, (r) => r.segment)),
      selectField("gouvernorat", "Gouvernorat", facet(rows, (r) => r.gouvernorat)),
      selectField(
        "next_typology",
        "Motif probable",
        facet(rows, (r) => r.next_typology, (v) => `${v} · ${rows.find((r) => r.next_typology === v)?.next_typology_label ?? ""}`),
      ),
      numberField("churn", "Risque churn (%)"),
      numberField("qoe_score", "QoE"),
      numberField("value", "Valeur (P0–P100)"),
      numberField("priority", "Priorité"),
      selectField("action", "Action recommandée", facet(rows, (r) => r.action)),
    ],
    accessors: {
      churn: (r) => 100 * r.churn_score,
      value: (r) => Math.round(100 * r.value_pct),
      priority: (r) => 100 * r.priority,
    },
  };
}
