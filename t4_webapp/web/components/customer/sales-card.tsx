"use client";

import { BanIcon, ShieldAlertIcon, ShieldCheckIcon, TagIcon } from "lucide-react";

import { Badge } from "@/components/ui/badge";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Skeleton } from "@/components/ui/skeleton";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { useApi } from "@/lib/api";

export interface SalesAdvice {
  msisdn: string;
  approach: { rule: "A0" | "A1" | "A2" | "A3" | "A4"; text: string };
  offers: { rule: string; offer: string | null; why: string }[];
  talking_points: string[];
  do_not: string[];
  rules: Record<string, string>;
  missing_data: string[];
}

/** Short verdict per approach rule; tone says whether selling is allowed. */
const APPROACH: Record<SalesAdvice["approach"]["rule"], { label: string; tone: string; icon: typeof BanIcon }> = {
  A1: { label: "Ne rien vendre", tone: "bg-red-700 text-white", icon: BanIcon },
  A2: { label: "Fidéliser d'abord", tone: "bg-orange-700 text-white", icon: ShieldAlertIcon },
  A3: { label: "Régler la demande, puis proposer", tone: "bg-amber-200 text-amber-950", icon: ShieldAlertIcon },
  A4: { label: "Rassurer d'abord", tone: "bg-amber-200 text-amber-950", icon: ShieldAlertIcon },
  A0: { label: "Vente possible", tone: "bg-emerald-700 text-white", icon: ShieldCheckIcon },
};

const MISSING_LABEL: Record<string, string> = {
  type_offre: "type d'offre",
  data_use_pct: "usage data",
  entity_name: "point de vente",
};

function RuleCode({ code, text }: { code: string; text?: string }) {
  return (
    <Tooltip>
      <TooltipTrigger asChild>
        <span tabIndex={0} className="text-muted-foreground cursor-help font-mono text-[11px] underline decoration-dotted underline-offset-2">
          {code}
        </span>
      </TooltipTrigger>
      <TooltipContent className="max-w-xs">{text ?? `Règle ${code}`}</TooltipContent>
    </Tooltip>
  );
}

/** The adviser's first card: what approach to take, what to offer (or not), and what to say. */
export function SalesCard({ msisdn }: { msisdn: string }) {
  const q = useApi<SalesAdvice>(`/advice/${encodeURIComponent(msisdn)}`);
  if (q.isError) return null;
  const a = q.data;
  if (!a) return <Skeleton className="h-44 w-full rounded-xl" />;
  const ap = APPROACH[a.approach.rule];
  const sellNothing = a.approach.rule === "A1";

  return (
    <Card className="gap-4 shadow-none" aria-labelledby="sales-title">
      <CardHeader className="flex flex-wrap items-start justify-between gap-3">
        <div className="flex min-w-0 flex-col gap-2">
          <CardTitle id="sales-title">Conseil commercial</CardTitle>
          <div className="flex flex-wrap items-center gap-2">
            <Badge className={`${ap.tone} h-7 gap-1.5 px-2.5 text-sm`}>
              <ap.icon className="size-4" aria-hidden />
              {ap.label}
            </Badge>
            <RuleCode code={a.approach.rule} text={a.approach.text} />
          </div>
          <CardDescription className="max-w-3xl">{a.approach.text}</CardDescription>
        </div>
      </CardHeader>
      <CardContent className="grid gap-5 md:grid-cols-[1fr_1fr_0.9fr]">
        <section aria-labelledby="sales-offers" className="flex flex-col gap-2">
          <h3 id="sales-offers" className="text-sm font-medium">
            Offres à proposer
          </h3>
          {sellNothing ? (
            <p className="text-sm">Aucune : réparer d&apos;abord. Proposer un geste commercial et signaler le site.</p>
          ) : a.offers.length === 0 ? (
            <p className="text-muted-foreground text-sm">Pas d&apos;offre qui s&apos;applique à ce client pour l&apos;instant.</p>
          ) : (
            <ul className="flex flex-col gap-2">
              {a.offers.map((o) => (
                <li key={o.rule} className="flex items-start gap-2 text-sm">
                  <TagIcon className="text-brand-ink mt-0.5 size-4 shrink-0" aria-hidden />
                  <span className="min-w-0">
                    <span className="font-medium">{o.offer ?? "—"}</span>{" "}
                    <RuleCode code={o.rule} text={a.rules[o.rule]} />
                    <span className="text-muted-foreground block text-xs">{o.why}</span>
                  </span>
                </li>
              ))}
            </ul>
          )}
        </section>
        <section aria-labelledby="sales-say" className="flex flex-col gap-2">
          <h3 id="sales-say" className="text-sm font-medium">
            À dire au client
          </h3>
          <ul className="flex list-disc flex-col gap-1.5 pl-4 text-sm">
            {a.talking_points.map((t) => (
              <li key={t}>{t}</li>
            ))}
          </ul>
        </section>
        <section aria-labelledby="sales-dont" className="flex flex-col gap-2">
          <h3 id="sales-dont" className="text-sm font-medium">
            À ne pas dire
          </h3>
          <ul className="text-muted-foreground flex list-disc flex-col gap-1.5 pl-4 text-xs">
            {a.do_not.map((t) => (
              <li key={t}>{t}</li>
            ))}
          </ul>
          {a.missing_data.length > 0 && (
            <p className="text-muted-foreground text-xs">
              Données absentes, règles concernées ignorées : {a.missing_data.map((m) => MISSING_LABEL[m] ?? m).join(", ")}.
            </p>
          )}
        </section>
      </CardContent>
    </Card>
  );
}
