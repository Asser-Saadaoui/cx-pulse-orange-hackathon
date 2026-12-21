"use client";

import { useQuery } from "@tanstack/react-query";
import {
  MapIcon,
  MapPinIcon,
  RadioTowerIcon,
  SearchIcon,
  SlidersHorizontalIcon,
  UserIcon,
} from "lucide-react";
import { useRouter } from "next/navigation";
import { useEffect, useState } from "react";

import { Button } from "@/components/ui/button";
import {
  Command,
  CommandDialog,
  CommandEmpty,
  CommandGroup,
  CommandInput,
  CommandItem,
  CommandList,
} from "@/components/ui/command";
import {
  Popover,
  PopoverContent,
  PopoverTrigger,
} from "@/components/ui/popover";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group";
import { apiGet, useApi, type Meta, type SearchHit } from "@/lib/api";
import { useFilters } from "@/lib/use-filters";

const TYPE_LABEL = {
  gouvernorat: "Gouvernorat",
  delegation: "Délégation",
  site: "Site",
  client: "Client",
};
const ICONS = {
  gouvernorat: MapIcon,
  delegation: MapPinIcon,
  site: RadioTowerIcon,
  client: UserIcon,
};

function SearchBox() {
  const [open, setOpen] = useState(false);
  const [q, setQ] = useState("");
  const [hits, setHits] = useState<SearchHit[]>([]);
  const router = useRouter();
  const { carry } = useFilters();

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "k" && (e.metaKey || e.ctrlKey)) {
        e.preventDefault();
        setOpen((o) => !o);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  useEffect(() => {
    if (q.trim().length < 2) return;
    const t = setTimeout(
      () =>
        apiGet<SearchHit[]>("/search", { q })
          .then(setHits)
          .catch(() => setHits([])),
      150,
    );
    return () => clearTimeout(t);
  }, [q]);
  const shown = q.trim().length < 2 ? [] : hits;

  const go = (h: SearchHit) => {
    setOpen(false);
    setQ("");
    if (h.type === "client") router.push(carry(`/client/${h.id}`));
    else if (h.type === "gouvernorat") router.push(carry("/", { gov: h.id }));
    else if (h.type === "delegation")
      router.push(carry("/", { gov: h.gov!, deleg: h.id }));
    else router.push(carry("/", { gov: h.gov!, deleg: h.deleg!, site: h.id }));
  };

  return (
    <>
      <Button
        variant="outline"
        className="text-muted-foreground min-w-[9rem] flex-1 justify-start gap-2 font-normal sm:max-w-md"
        onClick={() => setOpen(true)}
      >
        <SearchIcon className="size-4" />
        <span className="truncate">Rechercher client, site, zone…</span>
        <kbd className="bg-muted ml-auto hidden rounded px-1.5 font-mono text-[10px] sm:inline">
          Ctrl K
        </kbd>
      </Button>
      <CommandDialog
        open={open}
        onOpenChange={setOpen}
        title="Rechercher"
        description="Client, site ou zone"
      >
        <Command shouldFilter={false}>
          <CommandInput
            placeholder="Tapez au moins 2 caractères…"
            value={q}
            onValueChange={setQ}
          />
          <CommandList>
            <CommandEmpty>
              {q.length < 2 ? "Tapez pour chercher." : "Aucun résultat."}
            </CommandEmpty>
            {shown.length > 0 && (
              <CommandGroup heading="Résultats">
                {shown.map((h) => {
                  const Icon = ICONS[h.type];
                  return (
                    <CommandItem
                      key={`${h.type}-${h.id}`}
                      value={`${h.type}-${h.id}-${h.label}`}
                      onSelect={() => go(h)}
                    >
                      <Icon className="size-4" />
                      <span>{h.label}</span>
                      <span className="text-muted-foreground ml-auto text-xs">
                        {TYPE_LABEL[h.type]}
                      </span>
                    </CommandItem>
                  );
                })}
              </CommandGroup>
            )}
          </CommandList>
        </Command>
      </CommandDialog>
    </>
  );
}

function Filters({
  stacked = false,
  main = true,
  more = true,
}: {
  stacked?: boolean;
  main?: boolean;
  more?: boolean;
}) {
  const { product, segment, offer, usage, period, set } = useFilters();
  const meta = useApi<Meta>("/meta");
  return (
    <div
      className={stacked ? "flex flex-col gap-3" : "flex items-center gap-2"}
    >
      {main && (
        <>
          <span
            className={
              stacked ? "text-sm font-medium" : "text-muted-foreground text-xs"
            }
          >
            Produit
          </span>
          <ToggleGroup
            type="single"
            variant="outline"
            size="sm"
            value={product}
            onValueChange={(v) => v && set({ product: v })}
            aria-label="Ligne produit"
          >
            <ToggleGroupItem value="all">Tous produits</ToggleGroupItem>
            <ToggleGroupItem value="mobile">Mobile</ToggleGroupItem>
            <ToggleGroupItem value="maxbox">Maxbox</ToggleGroupItem>
          </ToggleGroup>
          <span
            className={stacked ? "text-sm font-medium" : "text-muted-foreground text-xs"}
            title="Fenêtre des chiffres réseau (heures dégradées). Les scores clients (churn, QoE) sont mensuels."
          >
            Période
          </span>
          <ToggleGroup
            type="single"
            variant="outline"
            size="sm"
            value={period}
            onValueChange={(v) => v && set({ period: v === "month" ? null : v, gran: null })}
            aria-label="Période des chiffres réseau"
          >
            <ToggleGroupItem value="day" title="Dernier jour">Jour</ToggleGroupItem>
            <ToggleGroupItem value="week" title="Dernière semaine">Semaine</ToggleGroupItem>
            <ToggleGroupItem value="month" title="Dernier mois">Mois</ToggleGroupItem>
          </ToggleGroup>
          {stacked && (
            <p className="text-muted-foreground -mt-1 text-xs">
              Change les chiffres réseau (sites dégradés, heures dégradées). Churn, QoE et contacts restent ceux du mois.
            </p>
          )}
          {stacked && <span className="text-sm font-medium">Segment</span>}
          <Select value={segment} onValueChange={(v) => set({ segment: v })}>
            <SelectTrigger
              size="sm"
              className={stacked ? "w-full" : "w-44"}
              aria-label="Segment"
            >
              <SelectValue placeholder="Segment" />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value="all">Tous les segments</SelectItem>
              {meta.data?.segments.map((s) => (
                <SelectItem key={s} value={s}>
                  {s}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </>
      )}
      {more && (
        <>
          {stacked && <span className="text-sm font-medium">Offre</span>}
          <Select value={offer} onValueChange={(v) => set({ offer: v })}>
            <SelectTrigger
              size="sm"
              className={stacked ? "w-full" : "w-40"}
              aria-label="Offre"
            >
              <SelectValue placeholder="Offre" />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value="all">Toutes les offres</SelectItem>
              {meta.data?.offers.map((o) => (
                <SelectItem key={o} value={o}>
                  {o}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
          {stacked && <span className="text-sm font-medium">Usage (QoE)</span>}
          <Select value={usage} onValueChange={(v) => set({ usage: v })}>
            <SelectTrigger
              size="sm"
              className={stacked ? "w-full" : "w-36"}
              aria-label="Usage pour la QoE"
            >
              <SelectValue placeholder="Usage" />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value="all">Tous usages</SelectItem>
              <SelectItem value="voix">Voix</SelectItem>
              <SelectItem value="data">Navigation / data</SelectItem>
              <SelectItem value="video">Vidéo</SelectItem>
            </SelectContent>
          </Select>
        </>
      )}
    </div>
  );
}

/** Shown under the header when the API cannot be reached, instead of skeletons that never resolve. */
function ApiDownBanner() {
  const health = useQuery({
    queryKey: ["health"],
    queryFn: () => apiGet<{ ok: boolean }>("/health"),
    refetchInterval: (q) => (q.state.status === "error" ? 5_000 : 60_000),
    retry: 0,
  });
  if (!health.isError) return null;
  // the API answers but has no model outputs yet (503 data_not_loaded): say so, it is not a breakdown
  if (String(health.error?.message).includes("data_not_loaded"))
    return (
      <div role="status" className="border-b border-amber-200 bg-amber-50 px-4 py-2 text-sm text-amber-950">
        <span className="font-medium">Données pas encore chargées.</span> Les résultats des modèles (churn, motifs de
        contact, QoE) ne sont pas encore installés sur le serveur. Les chiffres s&apos;afficheront dès qu&apos;ils le
        seront ; la page se met à jour toute seule.
      </div>
    );
  return (
    <div
      role="alert"
      className="border-b border-red-200 bg-red-50 px-4 py-2 text-sm text-red-900"
    >
      <span className="font-medium">Données momentanément indisponibles.</span>{" "}
      Les chiffres ne peuvent pas être chargés. La page se reconnecte toute
      seule ; si cela dure, prévenez l&apos;équipe qui gère l&apos;application.
    </div>
  );
}

export function SiteHeader() {
  const { product, segment, offer, usage, period } = useFilters();
  const meta = useApi<Meta>("/meta");
  const active =
    [product, segment, offer, usage].filter((v) => v !== "all").length + (period !== "month" ? 1 : 0);
  return (
    <div className="sticky top-0 z-20">
      <header className="bg-background/95 @container/header flex h-14 shrink-0 items-center gap-2 border-b px-3 backdrop-blur sm:gap-3 sm:px-4">
        <SearchBox />
        <div className="ml-auto flex items-center gap-2">
          {meta.data?.mock && (
            <span
              className="flex shrink-0 items-center gap-1.5 text-xs text-amber-800"
              title="Chiffres de test générés, pas des résultats réels"
            >
              <span className="size-1.5 rounded-full bg-amber-500" aria-hidden />
              <span className="hidden sm:inline">Données simulées</span>
              <span className="sm:hidden">Simulé</span>
            </span>
          )}
          <div className="hidden @7xl/header:block">
            <Filters more={false} />
          </div>
          <Popover>
            <PopoverTrigger asChild>
              <Button variant="outline" size="sm">
                <SlidersHorizontalIcon />
                Filtres
                {active > 0 && (
                  <span className="bg-primary text-primary-foreground rounded-full px-1.5 text-[11px] leading-4 tabular-nums">
                    {active}
                  </span>
                )}
              </Button>
            </PopoverTrigger>
            <PopoverContent align="end" className="w-72">
              <Filters stacked />
            </PopoverContent>
          </Popover>
        </div>
      </header>
      <ApiDownBanner />
    </div>
  );
}
