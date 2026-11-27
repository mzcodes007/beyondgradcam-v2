"use client";

import { useEffect, useMemo, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { Bar, BarChart, CartesianGrid, ErrorBar, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { Badge, Card, CardHeader, ErrorBox, Skeleton, Stat, Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui";
import { api, BIN_LABEL, fmt, fmtPct } from "@/lib/api";
import { cn } from "@/lib/utils";

/* eslint-disable @typescript-eslint/no-explicit-any */
type Bench = Record<string, any>;

const TT = { contentStyle: { background: "#131B25", border: "1px solid #263343", borderRadius: 8, fontSize: 12 }, cursor: { fill: "rgba(255,255,255,0.03)" } };
const AX = { tick: { fill: "#93A4B8", fontSize: 11 }, axisLine: false, tickLine: false } as const;
const METRICS = [
  ["morphalign", "MorphAlign@R ↑"], ["smt", "SMT ↑"], ["blr", "BLR ↓"], ["coherence", "Region coherence ↑"], ["loc_iou", "Loc-IoU ↑"],
  ["pointing", "Pointing ↑"], ["aopc_del", "AOPC-Del ↑"], ["ins_auc", "Insertion AUC ↑"], ["stability", "Stability ρ ↑"], ["ms", "ms / slide"],
];
const LABELS: Record<string, string> = { attention: "Raw ABMIL attention", emb_gradcam: "Emb-GradCAM", emb_gradcampp: "Emb-GradCAM++", ig: "Integrated Gradients", kernelshap: "KernelSHAP", rollout: "TransMIL rollout", morphsal: "MorphSal (ours)" };

export default function Benchmarks() {
  const [b, setB] = useState<Bench | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [metric, setMetric] = useState("morphalign");

  useEffect(() => { api<Bench>("/benchmarks").then(setB).catch((e) => setErr(e.message)); }, []);

  const t2 = useMemo(() => Object.entries(b?.cls_metrics?.rows ?? {}).map(([k, r]: [string, any]) => ({
    name: k.replace(" (", "\n("), short: k, auc: r.agg.auc.mean, std: r.agg.auc.std, ci: r.ensemble_auc_ci, auprc: r.agg.auprc.mean, ece: r.agg.ece.mean, eceb: r.agg.ece_before_ts.mean, brier: r.agg.brier.mean, sens: r.agg.sens_at_95spec.mean, bal: r.agg.bal_acc.mean, n: r.n_seeds, witness: r.witness_auc, model: r.model, backbone: r.backbone,
  })), [b]);
  const t3 = useMemo(() => Object.entries(b?.xai_metrics?.methods ?? {}).map(([m, d]: [string, any]) => ({
    m, name: LABELS[m] ?? m, value: metric === "ms" ? d.ms.mean : d[metric]?.mean, sd: metric === "ms" ? 0 : d[metric]?.std ?? 0, sanity: d.sanity.rho_mean, raw: d,
  })), [b, metric]);

  if (err) return <ErrorBox error={err} />;
  if (!b) return <div className="grid grid-cols-4 gap-3">{Array.from({ length: 8 }).map((_, i) => <Skeleton key={i} className="h-28" />)}</div>;
  const h = b.headline?.values ?? {};
  const tr = b.trust;
  const witness = [0, 1, 2, 3].map((i) => {
    const row: any = { bin: BIN_LABEL[i] };
    const ab = t2.find((r) => r.model === "abmil" && r.backbone === t2[t2.length - 1]?.backbone);
    const ms = t2.find((r) => r.model === "morphsal");
    row["AUC ABMIL"] = ab?.witness[i];
    row["AUC MorphSal"] = ms?.witness[i];
    row["MorphAlign GradCAM"] = b.xai_metrics?.by_bin?.emb_gradcam?.[i];
    row["MorphAlign MorphSal"] = b.xai_metrics?.by_bin?.morphsal?.[i];
    return row;
  });

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight">Benchmark Dashboard</h1>
          <p className="mt-1 text-sm text-fg-muted">Every number is read from <span className="num text-fg">results/*.json</span> written by the pipeline run.</p>
        </div>
        <div className="flex items-center gap-2 text-xs text-fg-dim">
          {b.is_smoke ? <Badge tone="cancer">SMOKE TEST – NOT REAL RESULTS</Badge> : <Badge tone="accent">real run</Badge>}
          <span className="num">budget {b.headline?._provenance?.budget} · git {b.headline?._provenance?.git_hash}</span>
        </div>
      </div>

      <div className={cn("grid grid-cols-2 gap-3 md:grid-cols-5", b.is_smoke && "relative")}>
        <Stat label="AUC · MorphSal-MIL" value={fmt(h.AUC_MORPHSAL)} sub={`M1 baseline ${fmt(h.AUC_ABMIL_M1)}`} tone="text-accent" />
        <Stat label="MorphAlign@R · MorphSal" value={fmt(h.MORPHALIGN_MORPHSAL)} sub={`GradCAM ${fmt(h.MORPHALIGN_GRADCAM)}`} tone="text-accent" />
        <Stat label="Boundary leakage reduction" value={h.BLR_REDUCTION_PCT == null ? "–" : `${h.BLR_REDUCTION_PCT.toFixed(1)}%`} sub="vs Emb-GradCAM" />
        <Stat label="Conformal coverage @ α=0.1" value={fmt(h.COVERAGE)} sub={`deferral ${fmtPct(h.DEFERRAL_RATE, 1)}`} />
        <Stat label="OOD AUROC · tissue acc" value={fmt(h.OOD_AUROC)} sub={`tissue head ${fmtPct(h.TISSUE_ACC_PHIKON, 1)}`} />
      </div>

      <Tabs defaultValue="cls">
        <TabsList className="w-fit">
          {[["cls", "Detection"], ["xai", "Explanations"], ["wit", "Witness rate"], ["abl", "Ablations"], ["trust", "Trust"], ["bio", "Biomarkers"], ["fig", "Figures"], ["md", "Report tables"]].map(([v, l]) => (
            <TabsTrigger key={v} value={v} className="px-4">{l}</TabsTrigger>
          ))}
        </TabsList>

        <TabsContent value="cls" className="mt-4 grid gap-4 lg:grid-cols-[1.1fr_1fr]">
          <Card>
            <CardHeader title="Slide-level AUC (mean ± std over seeds) — CRC-VAL-HE-7K mosaics" />
            <div className="h-80 px-2 pb-2">
              <ResponsiveContainer>
                <BarChart data={t2} margin={{ left: 0, right: 10, top: 10, bottom: 40 }}>
                  <CartesianGrid stroke="#1B2532" vertical={false} />
                  <XAxis dataKey="short" {...AX} interval={0} angle={-14} textAnchor="end" height={60} tick={{ fill: "#93A4B8", fontSize: 10 }} />
                  <YAxis {...AX} domain={[(d: number) => Math.max(0, Math.floor((d - 0.05) * 20) / 20), 1]} />
                  <Tooltip {...TT} formatter={(v: number) => v.toFixed(4)} />
                  <Bar dataKey="auc" radius={[4, 4, 0, 0]} fill="#2DD4BF">
                    <ErrorBar dataKey="std" stroke="#E6EDF3" width={6} />
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </Card>
          <Card className="overflow-x-auto">
            <CardHeader title="Table 2" />
            <table className="w-full text-xs">
              <thead><tr className="text-fg-dim">{["Model", "AUC [95% CI]", "AUPRC", "Bal.Acc", "Sens@95Spec", "ECE→TS", "Brier"].map((c) => <th key={c} className="px-2 py-1.5 text-left font-medium">{c}</th>)}</tr></thead>
              <tbody>
                {t2.map((r) => (
                  <tr key={r.short} className={cn("border-t border-ink-800", r.model === "morphsal" && "text-accent")}>
                    <td className="px-2 py-1.5">{r.short}<span className="text-fg-dim"> ×{r.n}</span></td>
                    <td className="num px-2">{fmt(r.auc)} <span className="text-fg-dim">[{fmt(r.ci[0], 3)}, {fmt(r.ci[1], 3)}]</span></td>
                    <td className="num px-2">{fmt(r.auprc)}</td><td className="num px-2">{fmt(r.bal)}</td><td className="num px-2">{fmt(r.sens)}</td>
                    <td className="num px-2">{fmt(r.eceb, 3)}→{fmt(r.ece, 3)}</td><td className="num px-2">{fmt(r.brier)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            {b.cls_metrics?.paired_test_morphsal_vs_abmil && (
              <div className="px-3 py-2 text-[11px] text-fg-dim">Paired bootstrap MorphSal vs ABMIL: ΔAUC {fmt(b.cls_metrics.paired_test_morphsal_vs_abmil.delta_auc, 4)}, p = {fmt(b.cls_metrics.paired_test_morphsal_vs_abmil.p_value, 4)}</div>
            )}
          </Card>
        </TabsContent>

        <TabsContent value="xai" className="mt-4 grid gap-4 lg:grid-cols-[1fr_1.2fr]">
          <Card>
            <CardHeader title="Explanation quality — cancer-positive test mosaics" right={
              <select value={metric} onChange={(e) => setMetric(e.target.value)} className="rounded-md border border-ink-600 bg-ink-800 px-2 py-1 text-xs">
                {METRICS.map(([k, l]) => <option key={k} value={k}>{l}</option>)}
              </select>} />
            <div className="h-80 px-2 pb-3">
              <ResponsiveContainer>
                <BarChart data={t3} layout="vertical" margin={{ left: 10, right: 20 }}>
                  <CartesianGrid stroke="#1B2532" horizontal={false} />
                  <XAxis type="number" {...AX} />
                  <YAxis type="category" dataKey="name" width={130} {...AX} />
                  <Tooltip {...TT} formatter={(v: number) => v?.toFixed(4)} />
                  <Bar dataKey="value" radius={3} fill="#56B4E9">
                    <ErrorBar dataKey="sd" stroke="#93A4B8" width={4} direction="x" />
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </Card>
          <Card className="overflow-x-auto">
            <CardHeader title={`Table 3 · n = ${b.xai_metrics?.n_slides ?? "–"} slides (KernelSHAP n = ${b.xai_metrics?.n_shap_slides ?? "–"})`} />
            <table className="w-full text-xs">
              <thead><tr className="text-fg-dim"><th className="px-2 py-1 text-left font-medium">Method</th>{METRICS.slice(0, 9).map(([, l]) => <th key={l} className="px-1.5 py-1 text-right font-medium">{l.replace(/ [↑↓]/, "")}</th>)}<th className="px-1.5 text-right font-medium">Sanity ρ</th></tr></thead>
              <tbody>
                {t3.map((r) => (
                  <tr key={r.m} className={cn("border-t border-ink-800", r.m === "morphsal" && "text-accent")}>
                    <td className="whitespace-nowrap px-2 py-1.5">{r.name}</td>
                    {METRICS.slice(0, 9).map(([k]) => <td key={k} className="num px-1.5 text-right">{fmt(r.raw[k]?.mean, 3)}</td>)}
                    <td className="num px-1.5 text-right">{fmt(r.sanity, 3)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            <div className="px-3 py-2 text-[11px] text-fg-dim">Post-hoc methods explain ABMIL; rollout explains TransMIL; MorphSal is intrinsic. Sanity ρ: lower = depends more on learned weights.</div>
          </Card>
        </TabsContent>

        <TabsContent value="wit" className="mt-4 grid gap-4 lg:grid-cols-2">
          {[["AUC", ["AUC ABMIL", "AUC MorphSal"]], ["MorphAlign@R", ["MorphAlign GradCAM", "MorphAlign MorphSal"]]].map(([title, keys]) => (
            <Card key={title as string}>
              <CardHeader title={`${title} by witness rate (tumor fraction)`} />
              <div className="h-72 px-2 pb-3">
                <ResponsiveContainer>
                  <LineChart data={witness} margin={{ left: 0, right: 16, top: 8 }}>
                    <CartesianGrid stroke="#1B2532" />
                    <XAxis dataKey="bin" {...AX} />
                    <YAxis {...AX} domain={[0, 1]} />
                    <Tooltip {...TT} formatter={(v: number) => v?.toFixed(3)} />
                    <Legend wrapperStyle={{ fontSize: 12 }} />
                    <Line dataKey={(keys as string[])[0]} stroke="#E69F00" strokeWidth={2} dot />
                    <Line dataKey={(keys as string[])[1]} stroke="#2DD4BF" strokeWidth={3} dot />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </Card>
          ))}
        </TabsContent>

        <TabsContent value="abl" className="mt-4">
          <Card className="overflow-x-auto">
            <CardHeader title="Table 5 — MorphSal-MIL ablations" />
            <table className="w-full text-sm">
              <thead><tr className="text-xs text-fg-dim">{["Variant", "AUC", "MorphAlign@R", "BLR ↓", "seeds"].map((c) => <th key={c} className="px-3 py-2 text-left font-medium">{c}</th>)}</tr></thead>
              <tbody>
                {Object.entries(b.ablations?.rows ?? {}).map(([k, v]: [string, any], i) => (
                  <tr key={k} className={cn("border-t border-ink-800", i === 0 && "text-accent")}>
                    <td className="px-3 py-2">{k}</td>
                    {[v.auc, v.morphalign, v.blr].map((x: number, j) => (
                      <td key={j} className="px-3"><div className="flex items-center gap-2"><div className="h-1.5 w-24 overflow-hidden rounded bg-ink-700"><div className="h-full bg-accent/70" style={{ width: `${(x ?? 0) * 100}%` }} /></div><span className="num">{fmt(x)}</span></div></td>
                    ))}
                    <td className="num px-3 text-fg-dim">{v.n_seeds}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </Card>
        </TabsContent>

        <TabsContent value="trust" className="mt-4 grid gap-4 lg:grid-cols-2">
          {tr && (
            <>
              <Card>
                <CardHeader title={`Split conformal (α = ${tr.conformal.alpha}) — ${tr.conformal.model}`} />
                <div className="grid grid-cols-2 gap-3 px-4 pb-4">
                  {["lac", "aps"].map((k) => (
                    <div key={k} className="space-y-2">
                      <div className="text-xs font-semibold uppercase text-fg-dim">{k}</div>
                      <Stat label="coverage" value={fmt(tr.conformal[k].coverage)} />
                      <Stat label="avg set size" value={fmt(tr.conformal[k].avg_set_size)} />
                      <Stat label="deferral rate" value={fmtPct(tr.conformal[k].deferral_rate, 1)} />
                    </div>
                  ))}
                </div>
              </Card>
              <Card>
                <CardHeader title="Risk–coverage (selective prediction)" />
                <div className="h-64 px-2 pb-3">
                  <ResponsiveContainer>
                    <LineChart margin={{ left: 0, right: 16, top: 8 }}>
                      <CartesianGrid stroke="#1B2532" />
                      <XAxis dataKey="x" type="number" domain={[0, 1]} {...AX} />
                      <YAxis {...AX} />
                      <Tooltip {...TT} />
                      <Legend wrapperStyle={{ fontSize: 12 }} />
                      {Object.entries(tr.uncertainty.risk_coverage).map(([k, rc]: [string, any], i) => (
                        <Line key={k} name={`${k} (AURC ${rc.aurc.toFixed(3)})`} data={rc.coverage.map((x: number, j: number) => ({ x, y: rc.risk[j] }))} dataKey="y" stroke={["#2DD4BF", "#E69F00", "#C08BFF"][i]} dot={false} strokeWidth={2} />
                      ))}
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </Card>
              {tr.ood && (
                <Card className="lg:col-span-2">
                  <CardHeader title="OOD detection (AUROC / FPR@95TPR)" />
                  <div className="grid grid-cols-2 gap-3 px-4 pb-4 md:grid-cols-6">
                    <Stat label="pooled · Mahalanobis" value={fmt(tr.ood.pooled_mahalanobis.auroc)} tone="text-ood" />
                    <Stat label="pooled · energy" value={fmt(tr.ood.pooled_energy.auroc)} />
                    {Object.entries(tr.ood.per_type).map(([k, v]: [string, any]) => (
                      <Stat key={k} label={k.replace("ood_", "")} value={fmt(v.mahalanobis.auroc)} sub={`FPR95 ${fmt(v.mahalanobis.fpr_at_95tpr, 2)} · energy ${fmt(v.energy.auroc, 2)}`} />
                    ))}
                  </div>
                  {tr.robustness && (
                    <div className="border-t border-ink-800 px-4 py-3 text-xs text-fg-muted">
                      Robustness (AUC MorphSal / MorphAlign MorphSal):{" "}
                      {Object.entries(tr.robustness).filter(([, v]) => typeof v === "object").map(([k, v]: [string, any]) => <span key={k} className="num mr-3">{k}: {fmt(v.auc_morphsal, 3)} / {fmt(v.morphalign_morphsal, 3)}</span>)}
                    </div>
                  )}
                </Card>
              )}
            </>
          )}
        </TabsContent>

        <TabsContent value="bio" className="mt-4">
          <Card className="p-4">
            <div className="mb-3 flex items-center gap-2"><div className="panel-title">Table 7 — research biomarkers</div><Badge tone="defer">research use only</Badge></div>
            <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
              <Stat label="Tumor-fraction MAE" value={fmt(b.biomarkers?.tumor_fraction_mae, 4)} />
              <Stat label="Tumor-fraction Pearson r" value={fmt(b.biomarkers?.tumor_fraction_r)} />
              <Stat label="TSR stroma-high/low accuracy" value={fmt(b.biomarkers?.tsr_accuracy)} sub={`n = ${b.biomarkers?.tsr_n}`} />
              <Stat label="TIL-proximity Pearson r" value={fmt(b.biomarkers?.til_r)} sub={`n = ${b.biomarkers?.til_n}`} />
            </div>
          </Card>
        </TabsContent>

        <TabsContent value="fig" className="mt-4 grid gap-4 md:grid-cols-2">
          {Object.entries(b.figure_urls ?? {}).map(([f, u]: [string, any]) => (
            <Card key={f} className="overflow-hidden">
              <CardHeader title={f.replace(".png", "")} right={<a href={u} target="_blank" rel="noreferrer" className="text-xs text-accent">open</a>} />
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img src={u} alt={f} loading="lazy" className="w-full bg-white" />
            </Card>
          ))}
        </TabsContent>

        <TabsContent value="md" className="mt-4">
          <Card className="prose-invert max-w-none overflow-x-auto p-6 text-sm [&_h1]:mb-3 [&_h1]:text-xl [&_h1]:font-semibold [&_h2]:mb-2 [&_h2]:mt-6 [&_h2]:text-base [&_h2]:font-semibold [&_p]:my-2 [&_p]:text-fg-muted [&_table]:my-2 [&_table]:w-full [&_td]:border-t [&_td]:border-ink-800 [&_td]:px-2 [&_td]:py-1 [&_th]:px-2 [&_th]:py-1 [&_th]:text-left [&_th]:text-fg-dim [&_pre]:rounded-lg [&_pre]:bg-ink-900 [&_pre]:p-3 [&_code]:font-mono [&_blockquote]:border-l-2 [&_blockquote]:border-cancer [&_blockquote]:pl-3 [&_li]:ml-5 [&_li]:list-disc">
            <ReactMarkdown remarkPlugins={[remarkGfm]}>{b.report_md ?? "No report generated yet."}</ReactMarkdown>
          </Card>
        </TabsContent>
      </Tabs>
    </div>
  );
}
