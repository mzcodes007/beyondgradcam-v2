"use client";

import { Search } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { CaseCard } from "@/components/case-card";
import { Badge, ErrorBox, Skeleton } from "@/components/ui";
import { api, type CaseSummary } from "@/lib/api";
import { useApp } from "@/lib/app-context";
import { cn } from "@/lib/utils";

const FILTERS = [
  { id: "all", label: "All" },
  { id: "TP", label: "True positives" },
  { id: "TN", label: "True negatives" },
  { id: "failures", label: "Failures (FN/FP)" },
  { id: "deferred", label: "Deferred" },
  { id: "OOD", label: "OOD" },
  { id: "upload", label: "Uploads" },
];

export default function Library() {
  const [cases, setCases] = useState<CaseSummary[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [filter, setFilter] = useState("all");
  const [q, setQ] = useState("");
  const [bin, setBin] = useState<number | null>(null);
  const { mode, health } = useApp();

  useEffect(() => {
    api<{ cases: CaseSummary[] }>("/cases").then((r) => setCases(r.cases)).catch((e) => setError(e.message));
  }, []);

  const shown = useMemo(() => {
    if (!cases) return [];
    return cases.filter((c) => {
      if (filter === "failures" && !["FN", "FP"].includes(c.category)) return false;
      if (!["all", "failures"].includes(filter) && c.category !== filter && !(filter === "upload" && c.origin === "upload")) return false;
      if (bin != null && c.witness_bin !== bin) return false;
      if (q && !`${c.id} ${c.tags.join(" ")} ${c.decision}`.toLowerCase().includes(q.toLowerCase())) return false;
      return true;
    });
  }, [cases, filter, q, bin]);

  const counts = useMemo(() => {
    const m: Record<string, number> = {};
    for (const c of cases ?? []) m[c.category] = (m[c.category] ?? 0) + 1;
    return m;
  }, [cases]);

  if (error) return <ErrorBox error={error} />;

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight">Case Library</h1>
          <p className="mt-1 max-w-3xl text-sm text-fg-muted">
            Curated test slides from the external <span className="text-fg">CRC-VAL-HE-7K</span> cohort, never seen in training. The set includes honest failures: a missed tumor at a tiny witness rate, deferred and out-of-distribution cases.
            {mode === "teaching" && " Each slide is a mosaic of real H&E patches; the model must find tumor epithelium among stroma, muscle, mucosa and immune cells."}
          </p>
        </div>
        <div className="flex items-center gap-2 text-xs text-fg-dim">
          {health && <Badge tone={health.is_smoke ? "cancer" : "accent"}>{health.is_smoke ? "smoke artifacts" : `${health.budget} run`}</Badge>}
          <span className="num">{cases?.length ?? "…"} cases</span>
        </div>
      </div>

      <div className="flex flex-wrap items-center gap-2">
        {FILTERS.map((f) => (
          <button key={f.id} onClick={() => setFilter(f.id)} className={cn("rounded-full border px-3 py-1 text-xs transition-colors", filter === f.id ? "border-accent/60 bg-accent/15 text-accent" : "border-ink-700 text-fg-muted hover:text-fg")}>
            {f.label}
            {f.id !== "all" && f.id !== "failures" && counts[f.id] != null && <span className="num ml-1 opacity-60">{counts[f.id]}</span>}
          </button>
        ))}
        <div className="mx-2 h-5 w-px bg-ink-700" />
        {[0, 1, 2, 3].map((b) => (
          <button key={b} onClick={() => setBin(bin === b ? null : b)} className={cn("rounded-full border px-2.5 py-1 text-[11px] transition-colors", bin === b ? "border-cancer/60 bg-cancer/10 text-cancer" : "border-ink-700 text-fg-dim hover:text-fg")}>
            bin {b + 1}
          </button>
        ))}
        <div className="relative ml-auto">
          <Search size={14} className="absolute left-2.5 top-2.5 text-fg-dim" />
          <input value={q} onChange={(e) => setQ(e.target.value)} placeholder="Search cases…" className="h-9 w-60 rounded-lg border border-ink-700 bg-ink-900 pl-8 pr-3 text-sm outline-none placeholder:text-fg-dim focus:border-accent/60" />
        </div>
      </div>

      <div className="grid grid-cols-2 gap-3.5 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-6 2xl:grid-cols-8">
        {cases == null
          ? Array.from({ length: 16 }).map((_, i) => <Skeleton key={i} className="aspect-[0.78]" />)
          : shown.map((c, i) => <CaseCard key={c.id} c={c} i={i} />)}
      </div>
      {cases && shown.length === 0 && <div className="py-16 text-center text-sm text-fg-dim">No cases match these filters.</div>}
    </div>
  );
}
