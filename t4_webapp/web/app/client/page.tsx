"use client";

import { SearchIcon } from "lucide-react";
import { useRouter } from "next/navigation";
import { useMemo, useState } from "react";

import { customerColumns, customerFilters } from "@/components/customer-columns";
import { Grid } from "@/components/grid";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { useApi, type CustomerRow } from "@/lib/api";
import { useFilters } from "@/lib/use-filters";

export default function ClientIndex() {
  const f = useFilters();
  const router = useRouter();
  const [token, setToken] = useState("");
  const top = useApi<{ rows: CustomerRow[] }>("/actions/customers", { product: f.product, segment: f.segment, n: 100 });
  const cols = useMemo(() => customerColumns({ withRank: true, withGov: true }), []);
  const filters = useMemo(() => customerFilters(top.data?.rows ?? []), [top.data]);

  return (
    <div className="flex flex-col gap-4">
      <div>
        <h1 className="text-xl font-semibold">Vue client</h1>
        <p className="text-muted-foreground text-sm">
          Risque de churn (T1), prochain motif de contact (T2) et score QoE (T3) d&apos;un client, avec ce qui les explique.
        </p>
      </div>
      <Card>
        <CardContent>
          <form
            className="flex gap-2"
            onSubmit={(e) => {
              e.preventDefault();
              if (token.trim()) router.push(f.carry(`/client/${token.trim().toUpperCase()}`));
            }}
          >
            <Input
              value={token}
              onChange={(e) => setToken(e.target.value)}
              placeholder="Jeton client, par exemple MSI_4CLZPLADVJGB"
              className="font-mono"
            />
            <Button type="submit">
              <SearchIcon /> Ouvrir
            </Button>
          </form>
        </CardContent>
      </Card>
      <Card>
        <CardHeader>
          <CardTitle>Clients prioritaires</CardTitle>
          <CardDescription>Les 100 clients en tête de la liste d&apos;appels. Cliquez sur un jeton pour ouvrir sa fiche.</CardDescription>
        </CardHeader>
        <CardContent>
          <Grid<CustomerRow>
            data={top.data?.rows ?? []}
            columns={cols}
            rowId={(r) => r.msisdn}
            loading={top.isLoading}
            filters={filters}
          />
        </CardContent>
      </Card>
    </div>
  );
}
