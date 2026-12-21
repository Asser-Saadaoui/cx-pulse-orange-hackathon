"use client";

import { usePathname, useRouter, useSearchParams } from "next/navigation";
import { useCallback, useMemo } from "react";
import type { LayerId, Product } from "./api";

export type Period = "day" | "week" | "month";

/** All view state lives in the URL: back button = drill up, a URL = a saved view. */
export function useFilters() {
  const sp = useSearchParams();
  const router = useRouter();
  const pathname = usePathname();

  const f = useMemo(
    () => ({
      product: (sp.get("product") as Product) ?? "all",
      segment: sp.get("segment") ?? "all",
      offer: sp.get("offer") ?? "all",
      usage: sp.get("usage") ?? "all",
      layer: (sp.get("layer") as LayerId) ?? "churn",
      gov: sp.get("gov"),
      deleg: sp.get("deleg"),
      site: sp.get("site"),
      // network window: degraded hours over the last day, week or month (customer scores stay monthly)
      period: ((sp.get("period") ?? sp.get("gran")) as Period | null) ?? "month",
    }),
    [sp],
  );

  const set = useCallback(
    (patch: Record<string, string | null>, opts: { push?: boolean; path?: string } = {}) => {
      const p = new URLSearchParams(sp.toString());
      for (const [k, v] of Object.entries(patch)) {
        if (v === null || v === "" || v === "all") p.delete(k);
        else p.set(k, v);
      }
      const url = `${opts.path ?? pathname}${p.toString() ? `?${p}` : ""}`;
      if (opts.push) router.push(url, { scroll: false });
      else router.replace(url, { scroll: false });
    },
    [sp, router, pathname],
  );

  /** Keep product/segment when moving to another page. */
  const carry = useCallback(
    (path: string, extra: Record<string, string> = {}) => {
      const p = new URLSearchParams();
      if (f.product !== "all") p.set("product", f.product);
      if (f.segment !== "all") p.set("segment", f.segment);
      if (f.offer !== "all") p.set("offer", f.offer);
      if (f.usage !== "all") p.set("usage", f.usage);
      if (f.period !== "month") p.set("period", f.period);
      for (const [k, v] of Object.entries(extra)) p.set(k, v);
      return `${path}${p.toString() ? `?${p}` : ""}`;
    },
    [f.product, f.segment, f.offer, f.usage, f.period],
  );

  return { ...f, set, carry };
}
