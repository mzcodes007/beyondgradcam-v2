"use client";

import { motion } from "framer-motion";
import { Activity, BookOpen, FlaskConical, LayoutGrid, MessageSquareWarning, Swords, Upload } from "lucide-react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import type { ReactNode } from "react";
import { useApp, type Mode } from "@/lib/app-context";
import { cn } from "@/lib/utils";

const NAV = [
  { href: "/", label: "Case Library", icon: LayoutGrid },
  { href: "/analyze", label: "Analyze", icon: Upload },
  { href: "/benchmarks", label: "Benchmarks", icon: Activity },
  { href: "/arena", label: "Arena", icon: Swords },
  { href: "/feedback", label: "Feedback", icon: MessageSquareWarning },
  { href: "/docs/MODEL_CARD", label: "Model Card", icon: BookOpen },
];

const MODES: { id: Mode; label: string; hint: string }[] = [
  { id: "clinician", label: "Clinician", hint: "Clean view: decision, evidence, biomarkers" },
  { id: "researcher", label: "Researcher", hint: "All methods, raw numbers, per-slide metrics" },
  { id: "teaching", label: "Teaching", hint: "Explains tissue types and what pathologists look for" },
];

export function Shell({ children }: { children: ReactNode }) {
  const path = usePathname();
  const { mode, setMode, health } = useApp();
  return (
    <div className="flex min-h-screen flex-col">
      {health?.is_smoke && (
        <div className="sticky top-0 z-50 bg-gradient-to-r from-cancer/90 via-cancer to-cancer/90 py-1 text-center text-xs font-bold tracking-wide text-ink-950">
          ⚠ {health.watermark ?? "SMOKE TEST – NOT REAL RESULTS"} · synthetic data, for pipeline checks only
        </div>
      )}
      <header className="sticky top-0 z-40 border-b border-ink-700/70 bg-ink-950/80 backdrop-blur-xl" style={{ top: health?.is_smoke ? 24 : 0 }}>
        <div className="mx-auto flex h-14 max-w-[1800px] items-center gap-6 px-5">
          <Link href="/" className="flex items-center gap-2.5">
            <div className="grid h-8 w-8 place-items-center rounded-lg bg-gradient-to-br from-accent to-ood shadow-glow">
              <FlaskConical className="h-4.5 w-4.5 text-ink-950" size={18} />
            </div>
            <div className="leading-tight">
              <div className="text-sm font-semibold tracking-tight">MorphSal Studio</div>
              <div className="text-[10px] text-fg-dim">BeyondGradCAM 2.0 · pathology copilot</div>
            </div>
          </Link>
          <nav className="flex items-center gap-0.5">
            {NAV.map(({ href, label, icon: Icon }) => {
              const active = href === "/" ? path === "/" || path.startsWith("/case") : path.startsWith(href);
              return (
                <Link key={href} href={href} className={cn("relative flex items-center gap-1.5 rounded-md px-3 py-1.5 text-[13px] transition-colors", active ? "text-fg" : "text-fg-muted hover:text-fg")}>
                  {active && <motion.div layoutId="nav-pill" className="absolute inset-0 rounded-md bg-ink-700/80" transition={{ type: "spring", bounce: 0.15, duration: 0.4 }} />}
                  <Icon size={15} className="relative" />
                  <span className="relative">{label}</span>
                </Link>
              );
            })}
          </nav>
          <div className="ml-auto flex items-center gap-3">
            <div className="flex rounded-lg border border-ink-700 bg-ink-900 p-0.5">
              {MODES.map((m) => (
                <button key={m.id} title={m.hint} onClick={() => setMode(m.id)} className={cn("relative rounded-md px-2.5 py-1 text-xs font-medium transition-colors", mode === m.id ? "text-ink-950" : "text-fg-muted hover:text-fg")}>
                  {mode === m.id && <motion.div layoutId="mode-pill" className="absolute inset-0 rounded-md bg-accent" transition={{ type: "spring", bounce: 0.15, duration: 0.35 }} />}
                  <span className="relative">{m.label}</span>
                </button>
              ))}
            </div>
            {health && (
              <div className="hidden items-center gap-1.5 text-[11px] text-fg-dim xl:flex">
                <span className={cn("h-1.5 w-1.5 rounded-full", health.status === "ok" ? "bg-benign" : "bg-cancer")} />
                {health.backbone} · {health.budget} · {health.demo_mode ? "demo mode" : "live"}
              </div>
            )}
          </div>
        </div>
      </header>
      <main className="mx-auto w-full max-w-[1800px] flex-1 px-5 py-5">{children}</main>
      <footer className="border-t border-ink-800 py-3 text-center text-[11px] text-fg-dim">
        <span className="font-semibold text-defer">Research use only – not for clinical diagnosis.</span> · MorphSal (CSET343) — Mukund Zharotia, Rishi Singh Gurjar, Vihan Poonia ·{" "}
        {health?.git_hash && <span className="num">git {health.git_hash}</span>}
      </footer>
    </div>
  );
}
