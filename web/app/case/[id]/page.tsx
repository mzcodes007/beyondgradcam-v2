"use client";

import { ArrowLeft, ChevronLeft, ChevronRight, Columns2, Home, Keyboard, Layers3, MousePointerClick, Scissors } from "lucide-react";
import Link from "next/link";
import { useParams, useRouter } from "next/navigation";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { DecisionPill } from "@/components/case-card";
import { BiomarkerCards, ConceptWaterfall, DiagnosisPanel, NarrativePanel, SlideMetrics } from "@/components/panels";
import { PatchInspector } from "@/components/patch-inspector";
import { CompareViewer, SlideViewer, type Layers, type ViewerHandle } from "@/components/slide-viewer";
import { Badge, Button, Card, ErrorBox, Skeleton, Slider, Tip } from "@/components/ui";
import { api, fmt, fmtPct, METHOD_ORDER, METHOD_SHORT, type CaseSummary, type Evidence } from "@/lib/api";
import { useApp } from "@/lib/app-context";
import { COLORMAPS, gradientCss } from "@/lib/colormap";
import { cn } from "@/lib/utils";

type Overlay = "none" | "gt" | "pred";

export default function CaseViewer() {
  const { id } = useParams<{ id: string }>();
  const router = useRouter();
  const { mode, meta } = useApp();
  const [ev, setEv] = useState<Evidence | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [all, setAll] = useState<CaseSummary[]>([]);
  const [method, setMethod] = useState("morphsal");
  const [compareWith, setCompareWith] = useState("emb_gradcam");
  const [compare, setCompare] = useState(false);
  const [opacity, setOpacity] = useState(0.65);
  const [cmap, setCmap] = useState("inferno");
  const [tissue, setTissue] = useState<Overlay>("none");
  const [bounds, setBounds] = useState(true);
  const [cfx, setCfx] = useState(false);
  const [cell, setCell] = useState<[number, number] | null>(null);
  const [hover, setHover] = useState<[number, number] | null>(null);
  const [marks, setMarks] = useState<{ r: number; c: number; kind: string }[]>([]);
  const [toast, setToast] = useState<string | null>(null);
  const [showKeys, setShowKeys] = useState(false);
  const viewer = useRef<ViewerHandle>(null);

  useEffect(() => {
    setEv(null);
    setCell(null);
    setCfx(false);
    api<Evidence>(`/cases/${id}`).then(setEv).catch((e) => setErr(e.message));
    api<{ items: { r: number; c: number; kind: string }[] }>(`/feedback?case_id=${id}`).then((r) => setMarks(r.items)).catch(() => {});
  }, [id]);
  useEffect(() => {
    api<{ cases: CaseSummary[] }>("/cases").then((r) => setAll(r.cases)).catch(() => {});
  }, []);

  const methods = useMemo(() => {
    if (!ev) return [];
    const base = METHOD_ORDER.filter((m) => m in ev.maps);
    return mode === "clinician" ? base.filter((m) => ["morphsal", "emb_gradcam", "attention"].includes(m)) : base;
  }, [ev, mode]);

  const colors = useMemo(() => (meta ? meta.classes.map((c) => meta.colors[c]) : []), [meta]);
  const idx = all.findIndex((c) => c.id === id);
  const go = useCallback((d: number) => {
    if (idx < 0 || !all.length) return;
    router.push(`/case/${all[(idx + d + all.length) % all.length].id}`);
  }, [idx, all, router]);

  const feedback = useCallback(async (r: number, c: number, kind: "correct" | "wrong" | "missed") => {
    await api("/feedback", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ case_id: id, r, c, kind }) });
    setMarks((m) => [...m, { r, c, kind }]);
    setToast(`Feedback saved: ${kind} at (${r}, ${c})`);
    setTimeout(() => setToast(null), 2200);
  }, [id]);

  // keyboard shortcuts
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.target as HTMLElement)?.tagName === "INPUT") return;
      const n = parseInt(e.key, 10);
      if (n >= 1 && n <= methods.length) setMethod(methods[n - 1]);
      else if (e.key === "c") setCompare((v) => !v);
      else if (e.key === "b") setBounds((v) => !v);
      else if (e.key === "t") setTissue((v) => (v === "none" ? "gt" : v === "gt" ? "pred" : "none"));
      else if (e.key === "x") setCfx((v) => !v);
      else if (e.key === "o") setOpacity((v) => (v > 0 ? 0 : 0.65));
      else if (e.key === "h") viewer.current?.home();
      else if (e.key === "Escape") setCell(null);
      else if (e.key === "ArrowRight") go(1);
      else if (e.key === "ArrowLeft") go(-1);
      else if (e.key === "?") setShowKeys((v) => !v);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [methods, go]);

  if (err) return <ErrorBox error={err} />;
  if (!ev) {
    return (
      <div className="grid grid-cols-[1fr_420px] gap-4">
        <Skeleton className="h-[78vh]" />
        <div className="space-y-3"><Skeleton className="h-48" /><Skeleton className="h-56" /><Skeleton className="h-32" /></div>
      </div>
    );
  }

  const G = ev.grid;
  const mosaic = `${ev.static_prefix}/mosaic.jpg`;
  const boundaryMap = bounds ? (ev.gt?.tissue_map ?? ev.tissue_pred_map) : null;
  const tissueLayer = tissue === "none" ? null : { map: tissue === "gt" && ev.gt ? ev.gt.tissue_map : ev.tissue_pred_map, colors, opacity: 0.55 };
  const highlight = cfx && ev.counterfactual.cells_rc ? ev.counterfactual.cells_rc : null;
  const layersFor = (m: string): Layers => ({
    heat: opacity > 0 && ev.maps[m] ? { map: ev.maps[m], cmap, opacity } : null,
    tissue: tissueLayer,
    boundaries: boundaryMap,
    highlight,
    selected: cell,
    marks,
    padMask: ev.pad_mask,
  });
  const hoverTissue = hover && meta ? meta.classes[ev.tissue_pred_map[hover[0]][hover[1]]] : null;

  return (
    <div className="space-y-3">
      {/* header */}
      <div className="flex flex-wrap items-center gap-3">
        <Link href="/" className="text-fg-muted hover:text-fg"><ArrowLeft size={18} /></Link>
        <h1 className="num text-lg font-semibold">{ev.id}</h1>
        <DecisionPill decision={ev.prediction.decision} prob={ev.prediction.prob} />
        {ev.tags.map((t) => <Badge key={t} tone={t === "OOD-flagged" || t === "OOD" ? "ood" : t === "Deferred" ? "defer" : "neutral"}>{t}</Badge>)}
        <span className="text-xs text-fg-dim">{ev.source}{ev.variant && ` · perturbation: ${ev.variant}`}</span>
        <div className="ml-auto flex items-center gap-1">
          <Button size="icon" variant="ghost" onClick={() => go(-1)} title="previous case (←)"><ChevronLeft size={16} /></Button>
          <span className="num text-xs text-fg-dim">{idx + 1}/{all.length}</span>
          <Button size="icon" variant="ghost" onClick={() => go(1)} title="next case (→)"><ChevronRight size={16} /></Button>
          <Button size="icon" variant="ghost" onClick={() => setShowKeys((v) => !v)} title="keyboard shortcuts (?)"><Keyboard size={16} /></Button>
        </div>
      </div>

      <div className="grid gap-4 xl:grid-cols-[minmax(0,1fr)_430px]">
        {/* viewer column */}
        <div className="space-y-3">
          <Card className="flex flex-wrap items-center gap-x-4 gap-y-2 px-3 py-2">
            <div className="flex flex-wrap items-center gap-1">
              {methods.map((m, i) => (
                <Tip key={m} content={<><b>{meta?.methods[m] ?? METHOD_SHORT[m]}</b><br />key {i + 1}{ev.slide_metrics?.[m]?.morphalign != null && <> · MorphAlign {fmt(ev.slide_metrics[m].morphalign as number, 2)}</>}</>}>
                  <button onClick={() => setMethod(m)} className={cn("rounded-md border px-2.5 py-1 text-xs font-medium transition-all", method === m ? (m === "morphsal" ? "border-accent bg-accent text-ink-950 shadow-glow" : "border-fg-muted bg-ink-600 text-fg") : "border-ink-700 text-fg-muted hover:border-ink-500 hover:text-fg")}>
                    {METHOD_SHORT[m] ?? m}
                  </button>
                </Tip>
              ))}
            </div>
            <div className="flex items-center gap-2">
              <span className="text-[11px] text-fg-dim">opacity</span>
              <Slider value={opacity} onChange={setOpacity} className="w-24" />
            </div>
            <div className="flex items-center gap-1.5">
              {COLORMAPS.map((c) => (
                <button key={c} title={c} onClick={() => setCmap(c)} className={cn("h-4 w-8 rounded-sm border transition-all", cmap === c ? "border-white scale-110" : "border-transparent opacity-70 hover:opacity-100")} style={{ background: gradientCss(c) }} />
              ))}
            </div>
            <div className="ml-auto flex items-center gap-1">
              <Tip content="Tissue overlay: GT map → predicted map → off (t)">
                <Button size="sm" variant="ghost" active={tissue !== "none"} onClick={() => setTissue((v) => (v === "none" ? (ev.gt ? "gt" : "pred") : v === "gt" ? "pred" : "none"))}>
                  <Layers3 size={14} /> {tissue === "none" ? "Tissue" : tissue === "gt" ? "GT tissue" : "Pred tissue"}
                </Button>
              </Tip>
              <Button size="sm" variant="ghost" active={bounds} onClick={() => setBounds((v) => !v)} title="region boundaries (b)">Boundaries</Button>
              <Button size="sm" variant="ghost" active={compare} onClick={() => setCompare((v) => !v)} title="compare mode (c)"><Columns2 size={14} /> Compare</Button>
              <Button size="sm" variant="ghost" onClick={() => viewer.current?.home()} title="reset view (h)"><Home size={14} /></Button>
            </div>
          </Card>

          <div className="relative h-[calc(100vh-245px)] min-h-[520px] overflow-hidden rounded-xl border border-ink-700 bg-black">
            {compare ? (
              <CompareViewer url={mosaic} grid={G} left={layersFor(compareWith)} right={layersFor(method)} leftLabel={METHOD_SHORT[compareWith]} rightLabel={METHOD_SHORT[method]} onCellClick={(r, c) => setCell([r, c])} />
            ) : (
              <SlideViewer ref={viewer} url={mosaic} grid={G} layers={layersFor(method)} onCellClick={(r, c) => setCell([r, c])} onHover={setHover} />
            )}
            {compare && (
              <div className="absolute bottom-3 left-3 z-20 flex items-center gap-1 rounded-lg bg-ink-950/85 p-1 backdrop-blur">
                <span className="px-1.5 text-[11px] text-fg-dim">left:</span>
                {methods.filter((m) => m !== method).map((m) => (
                  <button key={m} onClick={() => setCompareWith(m)} className={cn("rounded px-2 py-0.5 text-[11px]", compareWith === m ? "bg-ink-600 text-fg" : "text-fg-muted hover:text-fg")}>{METHOD_SHORT[m]}</button>
                ))}
              </div>
            )}
            {!compare && (
              <div className="pointer-events-none absolute left-3 top-3 z-10 space-y-1">
                <div className="rounded-md bg-ink-950/80 px-2.5 py-1.5 text-xs backdrop-blur">
                  <span className={method === "morphsal" ? "text-accent" : "text-fg"}>{meta?.methods[method] ?? METHOD_SHORT[method]}</span>
                  {ev.slide_metrics?.[method] && mode !== "clinician" && <span className="num ml-2 text-fg-dim">MorphAlign {fmt(ev.slide_metrics[method].morphalign as number, 2)} · BLR {fmt(ev.slide_metrics[method].blr as number, 2)}</span>}
                </div>
                {hover && hoverTissue && (
                  <div className="rounded-md bg-ink-950/80 px-2.5 py-1.5 text-[11px] text-fg-muted backdrop-blur">
                    ({hover[0]}, {hover[1]}) · predicted <span style={{ color: meta?.colors[hoverTissue] }}>{hoverTissue}</span> · saliency {fmt(ev.maps[method]?.[hover[0]]?.[hover[1]], 2)}
                    {mode === "teaching" && meta && <div className="mt-1 max-w-sm text-fg">{meta.teaching[hoverTissue]}</div>}
                  </div>
                )}
              </div>
            )}
            <div className="pointer-events-none absolute bottom-3 left-1/2 z-10 -translate-x-1/2 rounded-full bg-ink-950/70 px-3 py-1 text-[11px] text-fg-dim backdrop-blur">
              <MousePointerClick size={11} className="mr-1 inline" /> click a cell to inspect · scroll to zoom
            </div>
            <PatchInspector caseId={ev.id} cell={cell} meta={meta} mode={mode} onClose={() => setCell(null)} onFeedback={feedback} />
            {showKeys && (
              <div className="absolute right-3 top-3 z-40 w-64 rounded-xl border border-ink-600 bg-ink-900/95 p-3 text-xs shadow-panel backdrop-blur">
                <div className="panel-title mb-2">Keyboard</div>
                {[["1–8", "switch method"], ["c", "compare mode"], ["b", "boundaries"], ["t", "tissue overlay"], ["x", "counterfactual"], ["o", "heatmap on/off"], ["h", "reset view"], ["← →", "prev/next case"], ["esc", "close inspector"]].map(([k, l]) => (
                  <div key={k} className="flex justify-between py-0.5"><span className="kbd">{k}</span><span className="text-fg-muted">{l}</span></div>
                ))}
              </div>
            )}
            {toast && <div className="absolute bottom-12 left-1/2 z-40 -translate-x-1/2 rounded-lg bg-accent px-3 py-1.5 text-xs font-medium text-ink-950 shadow-glow">{toast}</div>}
          </div>
        </div>

        {/* evidence column */}
        <div className="space-y-3 xl:max-h-[calc(100vh-150px)] xl:overflow-y-auto xl:pr-1">
          <DiagnosisPanel ev={ev} />
          {ev.counterfactual.applicable && (
            <Card className={cn("p-4 transition-all", cfx && "border-accent/50 shadow-glow")}>
              <div className="flex items-start justify-between gap-3">
                <div>
                  <div className="panel-title flex items-center gap-1.5"><Scissors size={12} /> Counterfactual</div>
                  {ev.counterfactual.found ? (
                    <p className="mt-1.5 text-[13px] text-fg-muted">
                      Removing these <span className="font-semibold text-fg">{ev.counterfactual.size}</span> patch{ev.counterfactual.size === 1 ? "" : "es"} makes the model call this slide benign: P(cancer) <span className="num text-cancer">{fmtPct(ev.counterfactual.p_original)}</span> → <span className="num text-benign">{fmtPct(ev.counterfactual.p_flipped)}</span>.
                    </p>
                  ) : (
                    <p className="mt-1.5 text-[13px] text-fg-muted">No flip after removing {ev.counterfactual.max_removed} patches (P stays {fmtPct(ev.counterfactual.p_after_max)}): the evidence is spread widely.</p>
                  )}
                </div>
                {ev.counterfactual.found && <Button size="sm" variant={cfx ? "default" : "secondary"} onClick={() => setCfx((v) => !v)}>{cfx ? "Hide" : "Show"} set</Button>}
              </div>
            </Card>
          )}
          <ConceptWaterfall ev={ev} meta={meta} mode={mode} />
          <BiomarkerCards ev={ev} meta={meta} />
          <NarrativePanel ev={ev} caseId={ev.id} />
          {mode === "researcher" && <SlideMetrics ev={ev} />}
          {mode === "researcher" && (
            <Card className="p-4 text-[11px] text-fg-dim">
              <div className="panel-title mb-1.5">Raw</div>
              <div className="num space-y-0.5">
                <div>per-seed P: {ev.prediction.per_seed.map((p) => p.toFixed(3)).join(", ")}</div>
                <div>T = {fmt(ev.prediction.temperature, 3)} · q̂ = {fmt(ev.prediction.conformal.qhat, 3)}</div>
                <div>Mahalanobis {fmt(ev.prediction.ood.mahalanobis, 1)} / thr {fmt(ev.prediction.ood.mahalanobis_threshold, 1)}</div>
                <div>provenance: {JSON.stringify(ev.provenance)}</div>
              </div>
            </Card>
          )}
        </div>
      </div>
    </div>
  );
}
