import type { Metadata } from "next";
import { IBM_Plex_Mono, IBM_Plex_Sans } from "next/font/google";
import { Suspense } from "react";
import "maplibre-gl/dist/maplibre-gl.css";
import "./globals.css";

import { AppSidebar } from "@/components/app-sidebar";
import { AssistantModal } from "@/components/assistant-ui/elements/assistant-modal.aui";
import { FilterMemory } from "@/components/filter-memory";
import { PageTransition } from "@/components/page-transition";
import { Providers } from "@/components/providers";
import { SiteHeader } from "@/components/site-header";
import { SidebarInset, SidebarProvider } from "@/components/ui/sidebar";

const plexSans = IBM_Plex_Sans({ variable: "--font-sans", subsets: ["latin"], weight: ["400", "500", "600", "700"] });
const plexMono = IBM_Plex_Mono({ variable: "--font-geist-mono", subsets: ["latin"], weight: ["400", "500"] });

export const metadata: Metadata = {
  title: "CX Pulse · Expérience client Tunisie",
  description: "Churn, motifs de contact et QoE des clients Orange Tunisie, sur une carte et en actions.",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="fr" className={`${plexSans.variable} ${plexMono.variable} h-full antialiased`}>
      <body className="min-h-full">
        <Providers>
          <Suspense>
            <SidebarProvider>
              <AppSidebar />
              <SidebarInset className="min-w-0">
                <SiteHeader />
                <main className="flex min-w-0 flex-1 flex-col gap-4 p-3 sm:p-4">
                  <PageTransition>{children}</PageTransition>
                </main>
              </SidebarInset>
            </SidebarProvider>
            <AssistantModal />
            <FilterMemory />
          </Suspense>
        </Providers>
      </body>
    </html>
  );
}
