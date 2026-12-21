"use client";

import {
  ActivityIcon,
  ColumnsIcon,
  InfoIcon,
  ListChecksIcon,
  MapIcon,
  MessageSquareWarningIcon,
  RadioTowerIcon,
  UserRoundSearchIcon,
  type LucideIcon,
} from "lucide-react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { Fragment, useLayoutEffect, useRef, useState, type ReactNode } from "react";

import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { cn } from "@/lib/utils";

type NavItem = { href: string; label: string; full: string; icon: LucideIcon };

// groups are separated by a thin line, like the reference rail
const GROUPS: NavItem[][] = [
  [
    { href: "/", label: "Carte", full: "Carte de la Tunisie", icon: MapIcon },
    { href: "/client", label: "Client", full: "Fiche client", icon: UserRoundSearchIcon },
  ],
  [
    { href: "/actions", label: "Actions", full: "Actions : qui appeler, quels sites, quels segments", icon: ListChecksIcon },
    { href: "/reseau", label: "Réseau", full: "Réseau : zones dégradées et plan curatif", icon: RadioTowerIcon },
    { href: "/suivi", label: "Suivi", full: "Suivi client", icon: MessageSquareWarningIcon },
  ],
  [
    { href: "/comparer", label: "Comparer", full: "Comparer deux zones", icon: ColumnsIcon },
  ],
];

const itemClass =
  "flex w-full flex-col items-center gap-1 rounded-xl px-1 py-2 text-[11px] leading-none transition-[background-color,color,box-shadow] duration-150 outline-none focus-visible:ring-2 focus-visible:ring-ring/50 [&_svg]:size-[18px]";

function RailTip({ label, children }: { label: string; children: ReactNode }) {
  return (
    <Tooltip>
      <TooltipTrigger asChild>{children}</TooltipTrigger>
      <TooltipContent side="right">{label}</TooltipContent>
    </Tooltip>
  );
}

const isActive = (href: string, path: string) => (href === "/" ? path === "/" : path.startsWith(href));

/**
 * Floating icon rail: logo tile, icon + short label per view. One white pill sits behind the active item and slides
 * to the item you click (it moves on the click, before the page has loaded, so the rail answers at once).
 */
export function AppSidebar() {
  const pathname = usePathname();
  const [clicked, setClicked] = useState<{ href: string; from: string } | null>(null);
  // the click target wins until the page actually changes
  const current = clicked && clicked.from === pathname ? clicked.href : null;
  const navRef = useRef<HTMLElement>(null);
  const [pill, setPill] = useState<{ top: number; height: number; animate: boolean } | null>(null);

  useLayoutEffect(() => {
    const nav = navRef.current;
    if (!nav) return;
    const place = (animate: boolean) => {
      const items = [...nav.querySelectorAll<HTMLElement>("[data-rail-item]")];
      const el = items.find((x) => (current ? x.dataset.railItem === current : isActive(x.dataset.railItem!, pathname)));
      setPill((prev) => (el ? { top: el.offsetTop, height: el.offsetHeight, animate: animate && prev !== null } : null));
    };
    place(true);
    // the observer reports once at start: ignore it, or it would cancel the slide that just began
    let first = true;
    const ro = new ResizeObserver(() => {
      if (first) first = false;
      else place(false);
    });
    ro.observe(nav);
    return () => ro.disconnect();
  }, [pathname, current]);

  return (
    <aside aria-label="Navigation" className="sticky top-0 z-30 flex h-svh shrink-0 p-2 sm:p-3">
      <nav ref={navRef} className="bg-sidebar relative flex w-[68px] flex-col items-center gap-1 rounded-2xl border px-1.5 py-3 shadow-[0_1px_3px_rgb(0_0_0/0.04)] sm:w-[76px]">
        <RailTip label="CX Pulse · Orange Tunisie, expérience client">
          <Link
            href="/"
            aria-label="CX Pulse, accueil"
            className="bg-primary text-primary-foreground mb-3 flex size-11 items-center justify-center rounded-xl shadow-[0_4px_12px_-4px_oklch(0.72_0.19_48/0.6)]"
          >
            <ActivityIcon className="size-5" aria-hidden />
          </Link>
        </RailTip>

        {pill && (
          <span
            aria-hidden
            className={cn(
              "bg-background pointer-events-none absolute inset-x-1.5 top-0 rounded-xl shadow-[0_1px_4px_rgb(0_0_0/0.08)]",
              pill.animate && "transition-[transform,height] duration-300 ease-[cubic-bezier(0.2,0,0,1)] motion-reduce:transition-none",
            )}
            style={{ transform: `translateY(${pill.top}px)`, height: pill.height }}
          />
        )}

        {GROUPS.map((group, gi) => (
          <Fragment key={gi}>
            {gi > 0 && <span className="bg-border my-1.5 h-px w-8" aria-hidden />}
            {group.map((n) => {
              const active = current ? current === n.href : isActive(n.href, pathname);
              return (
                <RailTip key={n.href} label={n.full}>
                  <Link
                    href={n.href}
                    data-rail-item={n.href}
                    aria-current={active ? "page" : undefined}
                    onClick={() => !isActive(n.href, pathname) && setClicked({ href: n.href, from: pathname })}
                    className={cn(
                      itemClass,
                      "relative",
                      active
                        ? "text-foreground font-medium [&_svg]:text-primary"
                        : "text-muted-foreground hover:text-foreground hover:bg-background/60",
                    )}
                  >
                    <n.icon aria-hidden />
                    <span>{n.label}</span>
                  </Link>
                </RailTip>
              );
            })}
          </Fragment>
        ))}

        <div className="mt-auto">
          <RailTip label="Jetons pseudonymisés uniquement. Limites © Map Tunisia (ODbL), fond © OpenStreetMap.">
            <button type="button" aria-label="Sources et confidentialité" className="text-muted-foreground hover:text-foreground rounded-lg p-2">
              <InfoIcon className="size-4" aria-hidden />
            </button>
          </RailTip>
        </div>
      </nav>
    </aside>
  );
}
