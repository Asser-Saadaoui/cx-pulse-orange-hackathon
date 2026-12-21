"use client";

import { ChevronLeftIcon, ColumnsIcon } from "lucide-react";
import Link from "next/link";
import dynamic from "next/dynamic";
import { useEffect, useMemo } from "react";

import { customerColumns, customerFilters } from "@/components/customer-columns";
import { Grid } from "@/components/grid";
import { KpiStrip } from "@/components/kpi-strip";
import { NationalPanel, SitePanel, ZonePanel } from "@/components/map/detail-panel";
import {
  Breadcrumb,
  BreadcrumbItem,
  BreadcrumbLink,
  BreadcrumbList,
  BreadcrumbPage,
  BreadcrumbSeparator,
} from "@/components/ui/breadcrumb";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import {
  Select,
  SelectContent,
  SelectGroup,
  SelectItem,
  SelectLabel,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Skeleton } from "@/components/ui/skeleton";
import {
  type Meta,
  useApi,
  type CustomerRow,
  type Kpis,
  type SiteDetail,
  type SitePoint,
  type ZoneDetail,
  type ZonesResp,
} from "@/lib/api";
import { LAYER_GROUPS, LAYER_SCALES } from "@/lib/format";
import { useFilters } from "@/lib/use-filters";

const TunisiaMap = dynamic(() => import("@/components/map/tunisia-map").then((m) => m.TunisiaMap), {
  ssr: false,
  loading: () => <Skeleton className="h-full min-h-[420px] w-full rounded-xl" />,
});

export default function MapPage() {
  const f = useFilters();
  const per = f.period === "month" ? null : f.period;
  const common = { product: f.product, segment: f.segment, offer: f.offer, usage: f.usage, period: per };

  const kpis = useApi<Kpis>("/kpis", { ...common, gov: f.gov, deleg: f.deleg });
  const govZones = useApi<ZonesResp>("/zones", { ...common, level: "gov", layer: f.layer });
  const delZones = useApi<ZonesResp>(f.gov ? "/zones" : null, { ...common, level: "deleg", layer: f.layer, gov: f.gov });
  const sites = useApi<SitePoint[]>(f.gov ? "/sites" : null, { ...common, layer: f.layer, gov: f.gov });
  const zone = useApi<ZoneDetail>(
    f.gov && !f.site ? `/zone/${f.deleg ? "deleg" : "gov"}/${f.deleg ?? f.gov}` : null,
    common,
  );
  const site = useApi<SiteDetail>(f.site ? `/site/${f.site}` : null, { period: per });
  const customers = useApi<{ total: number; rows: CustomerRow[] }>("/customers", {
    ...common,
    gov: f.gov,
    deleg: f.deleg,
    site: f.site,
    size: 50,
  });

  // /meta is already cached by the header, so the name shows at once (never the raw id "TN-42")
  const meta = useApi<Meta>("/meta");
  const govName = govZones.data?.zones.find((z) => z.id === f.gov)?.name ?? meta.data?.gouvernorats.find((g) => g.id === f.gov)?.name ?? (f.gov ? "…" : null);
  const delName = delZones.data?.zones.find((z) => z.id === f.deleg)?.name ?? site.data?.deleg_name ?? f.deleg;
  const scale = LAYER_SCALES[f.layer];
  const cols = useMemo(() => customerColumns(), []);
  const custFilters = useMemo(() => customerFilters(customers.data?.rows ?? []), [customers.data]);

  // A site link (agent, actions list, search) may carry only ?site=: complete gov + délégation from its record.
  const { site: siteId, gov, deleg, set } = f;
  const siteGov = site.data?.gov_id;
  const siteDeleg = site.data?.deleg_id;
  useEffect(() => {
    if (siteId && siteGov && siteDeleg && (gov !== siteGov || deleg !== siteDeleg)) set({ gov: siteGov, deleg: siteDeleg });
  }, [siteId, siteGov, siteDeleg, gov, deleg, set]);

  const up = () => {
    if (f.site) f.set({ site: null }, { push: true });
    else if (f.deleg) f.set({ deleg: null }, { push: true });
    else f.set({ gov: null }, { push: true });
  };

  return (
    <div className="flex flex-col gap-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2">
          {f.gov && (
            <Button variant="outline" size="icon-sm" onClick={up} aria-label="Remonter d'un niveau">
              <ChevronLeftIcon />
            </Button>
          )}
          <Breadcrumb>
            <BreadcrumbList>
              <BreadcrumbItem>
                {f.gov ? (
                  <BreadcrumbLink asChild>
                    <button type="button" onClick={() => f.set({ gov: null, deleg: null, site: null }, { push: true })}>
                      Tunisie
                    </button>
                  </BreadcrumbLink>
                ) : (
                  <BreadcrumbPage>Tunisie</BreadcrumbPage>
                )}
              </BreadcrumbItem>
              {f.gov && (
                <>
                  <BreadcrumbSeparator />
                  <BreadcrumbItem>
                    {f.deleg || f.site ? (
                      <BreadcrumbLink asChild>
                        <button type="button" onClick={() => f.set({ deleg: null, site: null }, { push: true })}>
                          {govName}
                        </button>
                      </BreadcrumbLink>
                    ) : (
                      <BreadcrumbPage>{govName}</BreadcrumbPage>
                    )}
                  </BreadcrumbItem>
                </>
              )}
              {f.deleg && (
                <>
                  <BreadcrumbSeparator />
                  <BreadcrumbItem>
                    {f.site ? (
                      <BreadcrumbLink asChild>
                        <button type="button" onClick={() => f.set({ site: null }, { push: true })}>
                          {delName}
                        </button>
                      </BreadcrumbLink>
                    ) : (
                      <BreadcrumbPage>{delName}</BreadcrumbPage>
                    )}
                  </BreadcrumbItem>
                </>
              )}
              {f.site && (
                <>
                  <BreadcrumbSeparator />
                  <BreadcrumbItem>
                    <BreadcrumbPage className="font-mono">{f.site}</BreadcrumbPage>
                  </BreadcrumbItem>
                </>
              )}
            </BreadcrumbList>
          </Breadcrumb>
        </div>
        <div className="flex w-full flex-wrap items-center gap-2 md:w-auto">
          <Select value={f.layer} onValueChange={(v) => f.set({ layer: v })}>
            <SelectTrigger size="sm" className="min-w-56 flex-1 md:flex-none" aria-label="Couche de la carte">
              <span className="text-muted-foreground text-xs">Carte :</span>
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              {LAYER_GROUPS.map((g) => (
                <SelectGroup key={g.label}>
                  <SelectLabel>{g.label}</SelectLabel>
                  {g.layers.map((l) => (
                    <SelectItem key={l} value={l}>
                      {LAYER_SCALES[l].short}
                    </SelectItem>
                  ))}
                </SelectGroup>
              ))}
            </SelectContent>
          </Select>
          <Button asChild variant="outline" size="sm">
            <Link href={f.carry("/comparer", f.gov ? { a: f.gov } : {})}>
              <ColumnsIcon /> Comparer
            </Link>
          </Button>
        </div>
      </div>

      <KpiStrip
        k={kpis.data}
        loading={kpis.isLoading}
        error={kpis.isError}
        scope={
          f.deleg ? `Délégation ${delName ?? ""}` : f.gov ? `Gouvernorat ${govName ?? ""}` : "Tunisie entière"
        }
      />

      <div className="grid gap-4 lg:grid-cols-[1fr_380px]">
        <div className="h-[420px] lg:h-[560px]">
          <TunisiaMap
            layer={f.layer}
            gov={f.gov}
            deleg={f.deleg}
            site={f.site}
            govValues={govZones.data?.zones ?? []}
            delegValues={delZones.data?.zones ?? []}
            sites={sites.data ?? []}
            onSelectGov={(id) => f.set({ gov: id, deleg: null, site: null }, { push: true })}
            onSelectDeleg={(id) => f.set({ deleg: id, site: null }, { push: true })}
            onSelectSite={(s) => f.set({ deleg: s.deleg_id, site: s.site }, { push: true })}
            onReset={() => f.set({ gov: null, deleg: null, site: null }, { push: true })}
          />
        </div>
        <div className="rounded-xl lg:h-[560px] lg:overflow-y-auto">
          {f.site ? (
            <SitePanel s={site.data} loading={site.isLoading} />
          ) : f.gov ? (
            <ZonePanel
              z={zone.data}
              loading={zone.isLoading}
              onSite={(s) => f.set({ site: s, deleg: sites.data?.find((x) => x.site === s)?.deleg_id ?? f.deleg }, { push: true })}
            />
          ) : (
            <NationalPanel
              zones={govZones.data?.zones ?? []}
              loading={govZones.isLoading}
              onSelect={(id) => f.set({ gov: id }, { push: true })}
              label={scale.short}
              fmt={scale.fmt}
              showValue={f.layer !== "churn"}
            />
          )}
        </div>
      </div>

      <Card>
        <CardHeader>
          <CardTitle>Clients à traiter · {f.site ?? delName ?? govName ?? "Tunisie"}</CardTitle>
          <CardDescription>
            Les 50 premiers selon la règle de priorité (probabilité nette × valeur × (1 + G), G selon la QoE) sur{" "}
            {customers.data ? customers.data.total.toLocaleString("fr-FR") : "…"} clients de la zone.
          </CardDescription>
        </CardHeader>
        <CardContent>
          <Grid<CustomerRow>
            key={`${f.gov}-${f.deleg}-${f.site}-${f.product}-${f.segment}`}
            data={customers.data?.rows ?? []}
            filters={custFilters}
            columns={cols}
            rowId={(r) => r.msisdn}
            loading={customers.isLoading}
          />
        </CardContent>
      </Card>
    </div>
  );
}
