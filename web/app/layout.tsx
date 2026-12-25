import type { Metadata, Viewport } from "next";
import type { ReactNode } from "react";
import { Shell } from "@/components/shell";
import "./globals.css";

export const metadata: Metadata = { title: "BTC AI Intelligence", description: "Analyse et prédiction BTC/USDT en simulation" };
export const viewport: Viewport = { themeColor: "#0f1216", colorScheme: "dark" };
export default function Layout({ children }: { children: ReactNode }) {
  return <html lang="fr"><body><Shell>{children}</Shell></body></html>;
}
