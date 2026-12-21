"use client";

import { useQueryClient } from "@tanstack/react-query";
import { useMemo } from "react";

import { Grid, header, type Col } from "@/components/grid";
import { facet, selectField, textField } from "@/components/table-filters";
import { Badge } from "@/components/ui/badge";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { apiPost, useApi } from "@/lib/api";

type UserAction = {
  id: string;
  created_at: string;
  status: "à faire" | "en cours" | "fait";
  kind: string;
  target: string;
  target_label: string | null;
  title: string;
  owner: string | null;
  note: string | null;
  due: string | null;
};

function StatusSelect({ a }: { a: UserAction }) {
  const qc = useQueryClient();
  return (
    <Select
      value={a.status}
      onValueChange={async (v) => {
        await apiPost(`/user-actions/${a.id}`, { status: v });
        await qc.invalidateQueries({ queryKey: ["/user-actions"] });
      }}
    >
      <SelectTrigger size="sm" className="w-28" aria-label={`Statut de ${a.title}`}>
        <SelectValue />
      </SelectTrigger>
      <SelectContent>
        <SelectItem value="à faire">À faire</SelectItem>
        <SelectItem value="en cours">En cours</SelectItem>
        <SelectItem value="fait">Fait</SelectItem>
      </SelectContent>
    </Select>
  );
}

/** Actions created from the map, the network plan or the agent, with their status. */
export function UserActionsCard() {
  const q = useApi<UserAction[]>("/user-actions");
  const cols = useMemo<Col<UserAction>[]>(
    () => [
      { accessorKey: "title", header: header("Action"), size: 280, cell: (i) => <span className="font-medium">{i.getValue() as string}</span> },
      {
        accessorKey: "target_label",
        header: header("Sur"),
        size: 200,
        cell: ({ row }) => <span className="text-xs">{row.original.target_label ?? row.original.target}</span>,
      },
      { accessorKey: "owner", header: header("Responsable"), size: 150, cell: (i) => (i.getValue() as string) ?? "—" },
      {
        accessorKey: "due",
        header: header("Échéance"),
        size: 110,
        cell: (i) => (i.getValue() ? new Date(i.getValue() as string).toLocaleDateString("fr-FR") : "—"),
      },
      {
        accessorKey: "created_at",
        header: header("Créée le"),
        size: 110,
        cell: (i) => new Date(i.getValue() as string).toLocaleDateString("fr-FR"),
      },
      { accessorKey: "status", header: header("Statut"), size: 140, cell: ({ row }) => <StatusSelect a={row.original} /> },
    ],
    [],
  );
  const rows = q.data ?? [];
  const open = rows.filter((r) => r.status !== "fait").length;
  return (
    <Card className="shadow-none">
      <CardHeader>
        <CardTitle className="flex items-center gap-2">
          Actions créées <Badge variant="secondary">{open} ouvertes</Badge>
        </CardTitle>
        <CardDescription>Créées depuis la carte, le plan réseau ou l&apos;agent. Changez le statut quand c&apos;est fait.</CardDescription>
      </CardHeader>
      <CardContent>
        {rows.length === 0 && !q.isLoading ? (
          <p className="text-muted-foreground text-sm">
            Aucune action pour l&apos;instant. Sur la carte, ouvrez un site ou une zone et cliquez « Créer une action ».
          </p>
        ) : (
          <Grid<UserAction>
            data={rows}
            columns={cols}
            rowId={(r) => r.id}
            loading={q.isLoading}
            filters={{
              fields: [
                selectField("status", "Statut", facet(rows, (x) => x.status)),
                textField("title", "Action"),
                textField("target_label", "Sur"),
                selectField("owner", "Responsable", facet(rows, (x) => x.owner)),
                selectField("kind", "Type", facet(rows, (x) => x.kind, (v) => ({ site: "Site", zone: "Zone", client: "Client", segment: "Segment" })[v] ?? v)),
              ],
            }}
          />
        )}
      </CardContent>
    </Card>
  );
}
