"use client";

import { motion } from "framer-motion";
import { AlertTriangle, HelpCircle } from "lucide-react";
import Link from "next/link";
import { BIN_LABEL, fmtPct, type CaseSummary } from "@/lib/api";
import { cn } from "@/lib/utils";
import { Badge } from "./ui";

const CAT_TONE: Record<string, string> = { TP: "benign", TN: "benign", FN: "cancer", FP: "cancer", deferred: "defer", OOD: "ood", upload: "accent" };
const CAT_LABEL: Record<string, string> = { TP: "True positive", TN: "True negative", FN: "False negative", FP: "False positive", deferred: "Deferred", OOD: "OOD", upload: "Upload" };

export function DecisionPill({ decision, prob }: { decision: string; prob: number }) {
  const tone = decision === "cancer" ? "text-cancer bg-cancer/12 border-cancer/40" : decision === "benign" ? "text-benign bg-benign/12 border-benign/40" : "text-defer bg-defer/12 border-defer/40";
  return (
    <span className={cn("inline-flex items-center gap-1.5 rounded-md border px-2 py-0.5 text-xs font-semibold", tone)}>
      {decision === "defer" ? <HelpCircle size={12} /> : <span className="h-1.5 w-1.5 rounded-full bg-current" />}
      {decision === "defer" ? "Defer" : decision === "cancer" ? "Cancer" : "Benign"}
      <span className="num font-normal opacity-80">{fmtPct(prob)}</span>
    </span>
  );
}

export function CaseCard({ c, i }: { c: CaseSummary; i: number }) {
  return (
    <motion.div initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: Math.min(i * 0.025, 0.4), duration: 0.25 }}>
      <Link href={`/case/${c.id}`} className="group block overflow-hidden rounded-xl border border-ink-700 bg-ink-850 transition-all hover:-translate-y-0.5 hover:border-accent/50 hover:shadow-glow">
        <div className="relative aspect-square overflow-hidden bg-ink-900">
          {/* eslint-disable-next-line @next/next/no-img-element */}
          <img src={c.thumb_url} alt={c.id} loading="lazy" className="h-full w-full object-cover transition-transform duration-500 group-hover:scale-[1.04]" />
          <div className="absolute inset-x-0 bottom-0 bg-gradient-to-t from-ink-950/95 via-ink-950/50 to-transparent p-2.5 pt-8">
            <DecisionPill decision={c.decision} prob={c.prob} />
          </div>
          {c.ood && (
            <div className="absolute right-2 top-2 flex items-center gap-1 rounded-md bg-ood/90 px-1.5 py-0.5 text-[10px] font-bold text-ink-950">
              <AlertTriangle size={11} /> OOD
            </div>
          )}
        </div>
        <div className="space-y-1.5 p-2.5">
          <div className="flex items-center justify-between">
            <span className="num truncate text-xs text-fg">{c.id}</span>
            <Badge tone={CAT_TONE[c.category] ?? "neutral"}>{CAT_LABEL[c.category] ?? c.category}</Badge>
          </div>
          <div className="flex items-center justify-between text-[11px] text-fg-dim">
            <span>GT: {c.label == null ? "n/a" : c.label ? <span className="text-cancer">cancer</span> : <span className="text-benign">benign</span>}</span>
            {c.label === 1 && c.witness_bin != null && c.witness_bin >= 0 && <span>tumor {fmtPct(c.tumor_fraction, 1)} · {BIN_LABEL[c.witness_bin]}</span>}
          </div>
        </div>
      </Link>
    </motion.div>
  );
}
