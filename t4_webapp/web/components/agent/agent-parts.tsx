"use client";

import { ThreadPrimitive, type ToolCallMessagePartComponent } from "@assistant-ui/react";
import { ArrowUpRightIcon, CheckIcon, Loader2Icon, MousePointerClickIcon, SearchCheckIcon, Undo2Icon, XIcon } from "lucide-react";
import { useParams, usePathname, useRouter, useSearchParams } from "next/navigation";
import { useEffect, useMemo, useState, type PropsWithChildren } from "react";

import { ToolFallback } from "@/components/assistant-ui/elements/tool-fallback.aui";
import { Button } from "@/components/ui/button";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { apiPost, useApi, type LayerId, type Meta } from "@/lib/api";
import { LAYER_SCALES } from "@/lib/format";
import { useQueryClient } from "@tanstack/react-query";
import { toast } from "sonner";

export type UiAction = {
  type: "open_customer" | "open_site" | "open_zone" | "open_actions" | "set_layer" | "open_compare" | "create_action" | "open_page";
  id: string;
  label: string;
};

/** Table names → words a sales adviser understands. */
export const SOURCE_LABELS: Record<string, string> = {
  customers: "scores clients (churn, motif, QoE)",
  site_scores: "état des sites",
  qoe_components: "détail de la QoE",
  qoe_formula: "formule QoE",
  points_of_sale: "points de vente",
};

type ZoneRow = { id: string; name: string; value: number | null };
type Named = { rows: { site?: string; segment?: string; msisdn?: string }[] };
type CustomerCtx = {
  msisdn: string;
  qoe_score: number | null;
  at_risk?: boolean;
  segment?: string;
  next_typology?: string | null;
  unresolved?: boolean;
  gouvernorat?: string;
};

/** Why-question phrased for the layer the map shows; keeps the zone name so the agent finds the zone. */
function whyQuestion(layer: LayerId, name: string) {
  switch (layer) {
    case "churn":
      return `Pourquoi ${name} a autant de clients à risque ?`;
    case "qoe":
      return `Pourquoi la QoE est basse à ${name} ?`;
    case "typology":
      return `Pourquoi ${name} a autant de contacts techniques ?`;
    default:
      return `Pourquoi ${name} ressort sur la carte ?`;
  }
}

/** The zone that looks worst on the current layer (max, or min when a high value is good). */
function worstZone(zones: ZoneRow[] | undefined, layer: LayerId) {
  const rows = (zones ?? []).filter((z) => typeof z.value === "number");
  if (!rows.length) return null;
  const worse = LAYER_SCALES[layer].higherIsWorse;
  return rows.reduce((a, b) => ((worse ? b.value! > a.value! : b.value! < a.value!) ? b : a));
}

/**
 * Suggestions built from what is on screen: the page, the selected zone, site or customer, the map layer, the
 * segment filter, and the data itself (worst zone, first site of the plan, first segment, first customer to call).
 * Each question uses a shape the agent understands (zone name, site code, customer token, "segment", "simule"…).
 */
function useContextSuggestions(): string[] {
  const pathname = usePathname();
  const params = useParams<{ msisdn?: string }>();
  const sp = useSearchParams();
  const meta = useApi<Meta>("/meta");
  const layer = (sp.get("layer") as LayerId) ?? "churn";
  const gov = sp.get("gov");
  const site = sp.get("site");
  const segFilter = sp.get("segment");
  const product = sp.get("product");
  const msisdn = pathname.startsWith("/client/") && params.msisdn ? decodeURIComponent(params.msisdn) : null;
  const onMap = pathname === "/";

  const customer = useApi<CustomerCtx>(msisdn ? `/customer/${msisdn}` : null);
  const zones = useApi<{ zones: ZoneRow[] }>(onMap && !gov && !site ? "/zones" : null, {
    level: "gov",
    layer,
    product,
    segment: segFilter,
  });
  const scoped = !msisdn && !site;
  const topSite = useApi<Named>(scoped ? "/actions/sites" : null, { gov, n: 1 });
  const topCust = useApi<Named>(scoped && pathname.startsWith("/actions") ? "/actions/customers" : null, {
    gov,
    product,
    segment: segFilter,
    n: 1,
  });

  return useMemo(() => {
    const govName = gov ? meta.data?.gouvernorats.find((g) => g.id === gov)?.name : undefined;
    const at = govName ? ` à ${govName}` : "";
    const site1 = topSite.data?.rows[0]?.site;
    const cust1 = topCust.data?.rows[0]?.msisdn;
    const out: (string | false | undefined | null)[] = [];

    if (msisdn) {
      const c = customer.data;
      if (c?.unresolved || c?.segment === "Irrité") out.push(`Que répondre à la réclamation de ${msisdn} ?`);
      if (c && c.qoe_score != null && c.qoe_score < 65) out.push(`Pourquoi la QoE de ${msisdn} est basse ?`);
      if (c?.at_risk) out.push(`Pourquoi ${msisdn} risque de partir ?`);
      out.push(`Quelle offre proposer à ${msisdn} ?`);
    } else if (site) {
      out.push(`Résumé du site ${site}`, `Qui appeler en premier sur le site ${site} ?`, `Crée une action sur le site ${site}`);
      if (govName) out.push(`Quels sites réparer en premier${at} ?`);
    } else if (pathname.startsWith("/reseau")) {
      out.push(
        `Simule la réparation des 5 premiers sites${at}`,
        site1 && `Résumé du site ${site1}`,
        `Quels sites réparer en premier${at} ?`,
        govName && whyQuestion("churn", govName),
      );
    } else if (pathname.startsWith("/comparer")) {
      const name = (id: string | null) => meta.data?.gouvernorats.find((g) => g.id === id)?.name;
      const a = name(sp.get("a") ?? "TN-42");
      const b = name(sp.get("b") ?? "TN-61");
      if (a && b) out.push(`Compare ${a} et ${b}`, whyQuestion("churn", a), whyQuestion("churn", b));
    } else if (pathname.startsWith("/actions")) {
      out.push(
        `Qui appeler en premier${at} ?`,
        cust1 && `Quelle offre proposer à ${cust1} ?`,
        site1 && `Résumé du site ${site1}`,
        `Quels segments cibler${at} ?`,
      );
    } else if (onMap && govName) {
      out.push(
        whyQuestion(layer, govName),
        site1 && `Résumé du site ${site1}`,
        `Qui appeler en premier${at} ?`,
        `Simule la réparation des 5 premiers sites${at}`,
        `Quels sites réparer en premier${at} ?`,
      );
    } else if (onMap) {
      const worst = worstZone(zones.data?.zones, layer);
      out.push(
        worst && whyQuestion(layer, worst.name),
        "Qui appeler en premier, par valeur en jeu ?",
        site1 && `Résumé du site ${site1}`,
        "Quels segments cibler ?",
      );
    } else {
      out.push(
        "Qui appeler en premier, par valeur en jeu ?",
        site1 && `Résumé du site ${site1}`,
        `Quels segments cibler${at} ?`,
        "Comment est calculée la QoE ?",
      );
    }
    return [...new Set(out.filter((q): q is string => Boolean(q)))].slice(0, 4);
  }, [msisdn, customer.data, site, pathname, onMap, gov, layer, sp, meta.data, zones.data, topSite.data, topCust.data]);
}

export function AgentWelcome() {
  const suggestions = useContextSuggestions();
  return (
    <div className="mb-4 flex flex-col gap-3 px-2">
      <p className="text-lg font-semibold tracking-tight">Que voulez-vous savoir ?</p>
      <div className="flex flex-col gap-1.5">
        {suggestions.map((s) => (
          <ThreadPrimitive.Suggestion key={s} prompt={s} send asChild>
            <button
              type="button"
              className="hover:bg-accent focus-visible:ring-ring/50 rounded-lg border px-3 py-2 text-left text-sm transition-colors outline-none focus-visible:ring-2"
            >
              {s}
            </button>
          </ThreadPrimitive.Suggestion>
        ))}
      </div>
    </div>
  );
}

const a_ids = (a: UiAction) => a.id.split(",").map((x) => x.trim());

/** URL for an action, keeping the user's current filters (product, segment, layer, zone where relevant). */
function useActionUrl() {
  const sp = useSearchParams();
  return (a: UiAction) => {
    const keep = new URLSearchParams();
    for (const k of ["product", "segment", "offer", "usage"]) {
      const v = sp.get(k);
      if (v) keep.set(k, v);
    }
    const layer = sp.get("layer");
    const withLayer = () => {
      if (layer) keep.set("layer", layer);
    };
    switch (a.type) {
      case "open_customer":
        return `/client/${encodeURIComponent(a.id)}${keep.size ? `?${keep}` : ""}`;
      case "open_site":
        withLayer();
        keep.set("site", a.id);
        return `/?${keep}`;
      case "open_zone":
        withLayer();
        keep.set("gov", a.id);
        return `/?${keep}`;
      case "open_actions":
        keep.set("tab", a.id || "customers");
        return `/actions?${keep}`;
      case "open_compare": {
        const [za, zb] = a_ids(a);
        keep.set("a", za);
        if (zb) keep.set("b", zb);
        return `/comparer?${keep}`;
      }
      case "open_page":
        return `/${a.id === "suivi" ? "suivi" : "reseau"}${keep.size ? `?${keep}` : ""}`;
      case "create_action":
        return null;
      case "set_layer": {
        // stay on the zone the user is looking at
        const all = new URLSearchParams(sp.toString());
        all.set("layer", a.id);
        return `/?${all}`;
      }
    }
  };
}

/** What the agent checked: live while it works, then one quiet line above the answer. */
function AgentSteps({ steps, running }: { steps: string[]; running: boolean }) {
  if (!steps.length) return null;
  if (running)
    return (
      <ul className="text-muted-foreground mb-2 flex flex-col gap-1 text-xs" aria-live="polite">
        {steps.map((s, i) => {
          const current = i === steps.length - 1;
          return (
            <li key={i} className="flex items-center gap-1.5">
              {current ? (
                <Loader2Icon className="size-3.5 animate-spin motion-reduce:animate-none" aria-hidden />
              ) : (
                <CheckIcon className="size-3.5 text-emerald-700" aria-hidden />
              )}
              <span className={current ? "text-foreground" : undefined}>
                {current ? "Je consulte : " : ""}
                {s}
              </span>
            </li>
          );
        })}
      </ul>
    );
  return (
    <p className="text-muted-foreground mb-2 flex items-start gap-1.5 text-xs">
      <SearchCheckIcon className="mt-px size-3.5 shrink-0 text-emerald-700" aria-hidden />
      <span>
        <span className="text-foreground font-medium">Vérifié dans les données : </span>
        {steps.join(" · ")}
      </span>
    </p>
  );
}

function ReplyMeta({ sources, mode }: { sources: string[]; mode: string }) {
  const ok = mode === "bedrock";
  const words = sources.map((s) => SOURCE_LABELS[s] ?? s);
  return (
    <div className="text-muted-foreground mt-1 flex items-center gap-2 text-xs">
      {words.length > 0 && <span>D&apos;après : {words.join(", ")}</span>}
      <Tooltip>
        <TooltipTrigger asChild>
          <span
            tabIndex={0}
            aria-label={`Mode de réponse : ${mode}`}
            className={`ml-auto inline-block size-2 shrink-0 rounded-full ${ok ? "bg-emerald-600" : "bg-amber-500"}`}
          />
        </TooltipTrigger>
        <TooltipContent side="left">Mode : {mode}</TooltipContent>
      </Tooltip>
    </div>
  );
}

/** Navigation actions run by themselves; anything that writes data still waits for "Confirmer". */
const AUTO_RUN: UiAction["type"][] = ["open_customer", "open_site", "open_zone", "open_actions", "set_layer", "open_compare", "open_page"];

/** Actions already run, so re-rendering an old message (panel reopened, phone ↔ desktop) never replays them. */
const executed = new Set<string>();

function UiActionCard({ a, callId }: { a: UiAction; callId: string }) {
  const router = useRouter();
  const urlFor = useActionUrl();
  const qc = useQueryClient();
  const auto = AUTO_RUN.includes(a.type);
  // an auto-run action is shown as done from its first render; the effect below performs it once
  const [state, setState] = useState<"pending" | "done" | "cancelled" | "reverted">(auto ? "done" : "pending");

  useEffect(() => {
    if (!auto || executed.has(callId)) return;
    executed.add(callId);
    const url = urlFor(a);
    if (url) router.push(url);
    // run once per action: deliberately not re-run when the URL helpers change
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [auto, callId]);

  const create = async () => {
    try {
      await apiPost("/user-actions", {
        kind: a.id.startsWith("TN-") ? "zone" : "site",
        target: a.id,
        target_label: a.id,
        title: a.label,
      });
      await qc.invalidateQueries({ queryKey: ["/user-actions"] });
      toast.success("Action créée", { description: "Suivez-la dans Actions › Actions créées." });
      setState("done");
    } catch {
      toast.error("L'action n'a pas pu être créée");
    }
  };

  return (
    <div className="mb-2 flex flex-col gap-1.5 rounded-md border px-3 py-2 text-sm">
      <div className="flex items-center gap-2 font-medium">
        {auto ? (
          <ArrowUpRightIcon className="text-brand-ink size-4" aria-hidden />
        ) : (
          <MousePointerClickIcon className="text-brand-ink size-4" aria-hidden />
        )}
        {a.type === "create_action" ? `Créer l'action « ${a.label} »` : a.label}
      </div>
      {auto ? (
        <div className="text-muted-foreground flex items-center gap-2 text-xs">
          <span>{state === "reverted" ? "Revenu à la page précédente." : "Fait automatiquement."}</span>
          {state === "done" && (
            <Button
              size="xs"
              variant="ghost"
              className="h-6 px-2"
              onClick={() => {
                router.back();
                setState("reverted");
              }}
            >
              <Undo2Icon /> Revenir
            </Button>
          )}
        </div>
      ) : state === "pending" ? (
        <div className="flex gap-2">
          <Button size="sm" onClick={create}>
            <CheckIcon /> Confirmer
          </Button>
          <Button size="sm" variant="outline" onClick={() => setState("cancelled")}>
            <XIcon /> Annuler
          </Button>
        </div>
      ) : (
        <span className="text-muted-foreground text-xs">{state === "done" ? "Action créée." : "Action annulée."}</span>
      )}
    </div>
  );
}

/** Renders the agent's UI actions and the reply footer (sources + mode). */
export const AgentActionCard: ToolCallMessagePartComponent = (props) => {
  if (props.toolName === "agent_steps") {
    const m = props.args as unknown as { steps: string[]; running: boolean };
    return <AgentSteps steps={m.steps} running={m.running} />;
  }
  if (props.toolName === "reply_meta") {
    const m = props.args as unknown as { sources: string[]; mode: string };
    return <ReplyMeta sources={m.sources} mode={m.mode} />;
  }
  if (props.toolName !== "ui_action") return <ToolFallback {...props} />;
  return <UiActionCard a={props.args as unknown as UiAction} callId={props.toolCallId} />;
};

/** Show the agent's proposed actions directly, not folded in a "1 tool call" group. */
export function InlineToolGroup({ children }: PropsWithChildren<{ group: unknown }>) {
  return <>{children}</>;
}
