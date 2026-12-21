"use client";

import { usePathname, useRouter, useSearchParams } from "next/navigation";
import { useEffect, useRef } from "react";

// The filters that apply to every page (zone and map layer stay per page, they belong to the link).
const KEYS = ["product", "segment", "offer", "usage", "period"] as const;
const STORE = "cx-filters-v1";

/**
 * Keeps the user's filters across pages and visits. Arriving on a page (sidebar, new visit) without any of these
 * filters in the URL puts the remembered ones back; any change made on a page, clearing included, is remembered.
 * A link that carries its own filters always wins.
 */
export function FilterMemory() {
  const sp = useSearchParams();
  const pathname = usePathname();
  const router = useRouter();
  const lastPath = useRef<string | null>(null);

  useEffect(() => {
    const arrived = lastPath.current !== pathname;
    lastPath.current = pathname;
    const inUrl = KEYS.filter((k) => sp.get(k) !== null);
    let saved: Record<string, string> = {};
    try {
      saved = JSON.parse(localStorage.getItem(STORE) ?? "{}");
    } catch {}

    if (arrived && inUrl.length === 0 && Object.keys(saved).length > 0) {
      const p = new URLSearchParams(sp.toString());
      for (const [k, v] of Object.entries(saved)) if ((KEYS as readonly string[]).includes(k)) p.set(k, v);
      router.replace(`${pathname}?${p}`, { scroll: false });
      return;
    }
    const now = Object.fromEntries(inUrl.map((k) => [k, sp.get(k) as string]));
    try {
      localStorage.setItem(STORE, JSON.stringify(now));
    } catch {}
  }, [sp, pathname, router]);

  return null;
}
