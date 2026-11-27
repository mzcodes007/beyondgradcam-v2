"use client";

import { AlertTriangle, FileDown, HelpCircle, Info, Sparkles } from "lucide-react";
import { useState } from "react";
import { Bar, BarChart, Cell, ReferenceLine, ResponsiveContainer, Tooltip as RTooltip, XAxis, YAxis } from "recharts";
import { api, DECISION_LABEL, fmt, fmtPct, METHOD_SHORT, type Evidence, type Meta } from "@/lib/api";
import type { Mode } from "@/lib/app-context";
import { cn } from "@/lib/utils";
import { Badge, Button, Card, CardHeader, Stat, Tip } from "./ui";

export function DiagnosisPanel({ ev }: { ev: Evidence }) {
  const p = ev.prediction;
  const tone = p.decision === "cancer" ? "text-cancer" : p.decision === "benign" ? "text-benign" : "text-defer";
  const pct = Math.round(p.prob * 100);
  return (
    <Card>
      <CardHeader title="Diagnosis" right={<span className="text-[10px] text-fg-dim">{p.model}</span>} />
      <div className="space-y-3 px-4 pb-4">
        <div className={cn("flex items-center gap-2 text-lg font-semibold", tone)}>
          {p.decision === "defer" ? <HelpCircle size={20} /> : <span className="h-2.5 w-2.5 rounded-full bg-current" />}
          {DECISION_LABEL[p.decision]}
        </div>
        <div>
          <div className="mb-1 flex justify-between text-[11px] text-fg-dim">
            <span>calibrated P(cancer)</span>
            <span className="num text-fg">
              {pct}% <span className="text-fg-dim">± {fmt(p.prob_std, 3)} (ensemble)</span>
            </span>
          </div>
          <div className="relative h-2.5 overflow-hidden rounded-full bg-ink-700">
            <div className="absolute inset-y-0 left-0 rounded-full bg-gradient-to-r from-benign via-defer to-cancer" style={{ width: `${pct}%`, transition: "width .6s" }} />
            <div className="absolute inset-y-0 w-px bg-white/60" style={{ left: "50%" }} />
          </div>
        </div>
        <div className="grid grid-cols-2 gap-2">
          <Tip content={`Split-conformal (${p.conformal.method}) prediction set at α = ${p.conformal.alpha}: contains the true label for ≥ ${Math.round((1 - p.conformal.alpha) * 100)}% of slides. Two labels (or none) means the model cannot commit → defer.`}>
            <div className="cursor-help rounded-lg border border-ink-700 bg-ink-900/70 px-3 py-2">
              <div className="flex items-center gap-1 text-[11px] text-fg-dim">conformal set <Info size={11} /></div>
              <div className="mt-1 flex flex-wrap gap-1">
                {p.conformal_set.length === 0 ? <Badge tone="defer">∅ (defer)</Badge> : p.conformal_set.map((s) => <Badge key={s} tone={s === "cancer" ? "cancer" : "benign"}>{s}</Badge>)}
              </div>
            </div>
          </Tip>
          <Tip content={p.ood.flag ? p.ood.reason : `Mahalanobis distance ${p.ood.mahalanobis.toFixed(1)} (threshold ${p.ood.mahalanobis_threshold.toFixed(1)}); ${fmtPct(p.ood.energy_outlier_fraction)} energy-outlier patches.`}>
            <div className={cn("cursor-help rounded-lg border px-3 py-2", p.ood.flag ? "border-ood/50 bg-ood/10" : "border-ink-700 bg-ink-900/70")}>
              <div className="flex items-center gap-1 text-[11px] text-fg-dim">OOD check <Info size={11} /></div>
              <div className={cn("mt-1 flex items-center gap-1 text-sm font-medium", p.ood.flag ? "text-ood" : "text-benign")}>
                {p.ood.flag ? <><AlertTriangle size={14} /> Out of distribution</> : "In distribution"}
              </div>
            </div>
          </Tip>
        </div>
        {p.ood.flag && p.ood.reason && <div className="rounded-md border border-ood/30 bg-ood/5 px-3 py-2 text-xs text-ood">{p.ood.reason}</div>}
        {ev.gt && (
          <div className="flex items-center justify-between rounded-md bg-ink-900/60 px-3 py-1.5 text-xs text-fg-muted">
            <span>Ground truth (test mosaic)</span>
            <span className={ev.gt.label ? "text-cancer" : "text-benign"}>{ev.gt.label ? `cancer · tumor ${fmtPct(ev.gt.tumor_fraction, 1)}` : "benign"}</span>
          </div>
        )}
      </div>
    </Card>
  );
}

export function ConceptWaterfall({ ev, meta, mode }: { ev: Evidence; meta: Meta | null; mode: Mode }) {
  const cw = ev.concepts;
  if (!cw.available || !cw.concepts) return null;
  const data = [
    ...cw.concepts.map((c) => ({ name: c.concept, full: c.name, v: c.contribution, act: c.activation })),
    { name: "resid.", full: "Residual (non-concept) evidence", v: cw.residual ?? 0, act: null },
    { name: "bias", full: "Bias", v: cw.bias ?? 0, act: null },
  ];
  return (
    <Card>
      <CardHeader title="Tissue-concept evidence" right={<span className="num text-[11px] text-fg-dim">logit {fmt(cw.logit, 2)}</span>} />
      <div className="h-56 px-2">
        <ResponsiveContainer>
          <BarChart data={data} layout="vertical" margin={{ left: 4, right: 16, top: 2, bottom: 2 }}>
            <XAxis type="number" tick={{ fill: "#63758A", fontSize: 10 }} axisLine={false} tickLine={false} />
            <YAxis type="category" dataKey="name" width={46} tick={{ fill: "#93A4B8", fontSize: 11 }} axisLine={false} tickLine={false} />
            <ReferenceLine x={0} stroke="#3A4A5E" />
            <RTooltip
              cursor={{ fill: "rgba(255,255,255,0.03)" }}
              contentStyle={{ background: "#131B25", border: "1px solid #263343", borderRadius: 8, fontSize: 12 }}
              formatter={(v: number, _n, item) => [`${v >= 0 ? "+" : ""}${v.toFixed(2)}${item.payload.act != null ? ` (activation ${item.payload.act.toFixed(2)})` : ""}`, item.payload.full]}
            />
            <Bar dataKey="v" radius={3}>
              {data.map((d, i) => <Cell key={i} fill={d.v >= 0 ? "#FF7A66" : "#3DDC97"} fillOpacity={d.act == null ? 0.45 : 0.9} />)}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>
      <div className="px-4 pb-3 text-[11px] leading-relaxed text-fg-dim">
        Bars show c<sub>k</sub>·w<sub>k</sub>, the contribution of each tissue concept to the cancer logit. Red pushes towards cancer and green towards benign.
        {mode === "teaching" && meta && <> The strongest driver here is <span className="text-fg">{meta.names[cw.concepts[0].concept]}</span>: {meta.teaching[cw.concepts[0].concept]}</>}
      </div>
    </Card>
  );
}

export function BiomarkerCards({ ev, meta }: { ev: Evidence; meta: Meta | null }) {
  const b = ev.biomarkers;
  const items = [
    { k: "tumor_fraction", label: "Tumor fraction", v: fmtPct(b.tumor_fraction_pred, 1), gt: ev.gt ? fmtPct(ev.gt.tumor_fraction, 1) : null, sub: `tissue-map estimate ${fmtPct(b.tumor_fraction_map, 1)}` },
    { k: "tsr", label: "Tumor–stroma ratio", v: b.tsr_pred == null ? "–" : b.tsr_pred.toFixed(2), gt: ev.gt?.tsr != null ? ev.gt.tsr.toFixed(2) : null, sub: b.tsr_high_pred == null ? "no tumor detected" : b.tsr_high_pred ? "stroma-high" : "stroma-low" },
    { k: "til", label: "TIL proximity", v: b.til_pred == null ? "–" : b.til_pred.toFixed(2), gt: ev.gt?.til_score != null ? ev.gt.til_score.toFixed(2) : null, sub: "lymphocytes bordering tumor" },
  ];
  return (
    <Card>
      <CardHeader title="Research biomarkers" right={<Badge tone="defer">research use</Badge>} />
      <div className="grid grid-cols-3 gap-2 px-4 pb-4">
        {items.map((it) => (
          <Tip key={it.k} content={meta?.biomarkers[it.k] ?? ""}>
            <div className="cursor-help">
              <Stat label={<span className="flex items-center gap-1">{it.label} <Info size={10} /></span>} value={it.v} sub={<>{it.sub}{it.gt && <span className="block text-fg-dim">GT {it.gt}</span>}</>} />
            </div>
          </Tip>
        ))}
      </div>
    </Card>
  );
}

export function NarrativePanel({ ev, caseId }: { ev: Evidence; caseId: string }) {
  const [nar, setNar] = useState(ev.narrative);
  const [busy, setBusy] = useState(false);
  const llm = async () => {
    setBusy(true);
    try {
      setNar(await api<Evidence["narrative"]>(`/cases/${caseId}/narrative?mode=llm`));
    } finally {
      setBusy(false);
    }
  };
  return (
    <Card>
      <CardHeader
        title="Narrative report"
        right={
          <div className="flex gap-1.5">
            <Button size="sm" variant="ghost" onClick={llm} disabled={busy} title="Grounded LLM rewrite (falls back to template without ANTHROPIC_API_KEY)">
              <Sparkles size={13} /> {busy ? "…" : "LLM"}
            </Button>
            <a href={`/api/report/${caseId}.pdf`} target="_blank" rel="noreferrer">
              <Button size="sm" variant="secondary"><FileDown size={13} /> PDF</Button>
            </a>
          </div>
        }
      />
      <div className="space-y-1.5 px-4 pb-4 text-[13px] leading-relaxed text-fg-muted">
        {nar.sentences.map((s, i) => <p key={i} className={i === 0 ? "text-fg" : ""}>{s}</p>)}
        <div className="flex items-center justify-between pt-1 text-[11px]">
          <span className="font-medium text-defer">{nar.disclaimer}</span>
          <span className="text-fg-dim">{nar.mode === "llm" ? `LLM · ${nar.model}` : "deterministic template"}</span>
        </div>
      </div>
    </Card>
  );
}

const METRIC_COLS = [
  ["morphalign", "MorphAlign"],
  ["smt", "SMT"],
  ["blr", "BLR↓"],
  ["coherence", "Coher."],
  ["loc_iou", "IoU"],
  ["pointing", "Point"],
];

export function SlideMetrics({ ev }: { ev: Evidence }) {
  if (!ev.slide_metrics) return null;
  const rows = Object.entries(ev.slide_metrics);
  return (
    <Card>
      <CardHeader title="Per-slide explanation metrics" right={<span className="text-[10px] text-fg-dim">vs GT tumor map</span>} />
      <div className="overflow-x-auto px-2 pb-3">
        <table className="w-full text-xs">
          <thead>
            <tr className="text-fg-dim">
              <th className="px-2 py-1 text-left font-medium">method</th>
              {METRIC_COLS.map(([, l]) => <th key={l} className="px-1.5 py-1 text-right font-medium">{l}</th>)}
            </tr>
          </thead>
          <tbody>
            {rows.map(([m, v]) => (
              <tr key={m} className={cn("border-t border-ink-800", m === "morphsal" && "text-accent")}>
                <td className="px-2 py-1">{METHOD_SHORT[m] ?? m}</td>
                {METRIC_COLS.map(([k]) => <td key={k} className="num px-1.5 py-1 text-right">{fmt(v[k] as number | null, 2)}</td>)}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Card>
  );
}
