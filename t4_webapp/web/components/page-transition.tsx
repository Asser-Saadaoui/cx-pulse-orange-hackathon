"use client";

import { usePathname } from "next/navigation";
import type { ReactNode } from "react";

/**
 * Each page fades in and rises 8 px when you change page (sidebar, links). Only the path is the key: changing a
 * filter or clicking a zone on the map does not replay it. Off for people who ask for reduced motion.
 */
export function PageTransition({ children }: { children: ReactNode }) {
  const pathname = usePathname();
  return (
    <div
      key={pathname}
      className="animate-in fade-in slide-in-from-bottom-2 flex min-w-0 flex-1 flex-col gap-4 duration-300 ease-out motion-reduce:animate-none"
    >
      {children}
    </div>
  );
}
