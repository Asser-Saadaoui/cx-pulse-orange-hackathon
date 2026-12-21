"use client";

import { usePathname, useRouter, useSearchParams } from "next/navigation";
import { useCallback, useEffect } from "react";

const KEY = "cx-nav-prev";
const CUR = "cx-nav-cur";

/** Records in-app navigation so "Retour" can go back to where the user came from (map, Actions…). */
export function NavTracker() {
  const pathname = usePathname();
  const sp = useSearchParams();
  useEffect(() => {
    const here = `${pathname}${sp.toString() ? `?${sp}` : ""}`;
    const cur = sessionStorage.getItem(CUR);
    if (cur && cur !== here) sessionStorage.setItem(KEY, cur);
    sessionStorage.setItem(CUR, here);
  }, [pathname, sp]);
  return null;
}

/** Go back inside the app when possible, else to `fallback`. */
export function useBack(fallback: string) {
  const router = useRouter();
  return useCallback(() => {
    if (sessionStorage.getItem(KEY)) router.back();
    else router.push(fallback);
  }, [router, fallback]);
}
