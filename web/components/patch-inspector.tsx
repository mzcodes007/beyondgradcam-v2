"use client";

import { AnimatePresence, motion } from "framer-motion";
import { X } from "lucide-react";
import { useEffect, useState } from "react";
import { api, fmt, METHOD_SHORT, type Meta, type PatchExplain } from "@/lib/api";
import type { Mode } from "@/lib/app-context";
import { cn } from "@/lib/utils";
import { Badge, Button, Skeleton } from "./ui";

const PIX = [
  ["none", "Original"],
  ["gradcam", "GradCAM"],
  ["gradcampp", "GradCAM++"],
  ["eigencam", "EigenCAM"],
  ["rollout", "ViT rollout"],
];

export function PatchInspector({
  caseId,
  cell,
  meta,
  mode,
  onClose,
  onFeedback,
}: {
  caseId: string;
  cell: [number, number] | null;
  meta: Meta | null;
  mode: Mode;
  onClose: () => void;
  onFeedback: (r: number, c: number, kind: "correct" | "wrong" | "missed") => void;
}) {
  const [data, setData] = useState<PatchExplain | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [pix, setPix] = useState("gradcam");
  const [opacity, setOpacity] = useState(0.75);

  useEffect(() => {
    if (!cell) return;
    setData(null);
    setErr(null);
    api<PatchExplain>(`/patch/${caseId}/${cell[0]}/${cell[1]}/explain`).then(setData).catch((e) => setErr(e.message));
  }, [caseId, cell]);

  const probs = data ? Object.entries(data.tissue_probs).sort((a, b) => b[1] - a[1]) : [];
  return (
    <AnimatePresence>
      {cell && (
        <motion.aside
          initial={{ x: 40, opacity: 0 }}
          animate={{ x: 0, opacity: 1 }}
          exit={{ x: 40, opacity: 0 }}
          transition={{ type: "spring", bounce: 0.1, duration: 0.35 }}
          className="panel absolute inset-y-0 right-0 z-30 flex w-[400px] flex-col overflow-y-auto border-accent/30"
        >
          <div className="flex items-center justify-between border-b border-ink-700 px-4 py-3">
            <div>
              <div className="panel-title">Patch inspector</div>
              <div className="num text-sm">row {cell[0]} · col {cell[1]}</div>
            </div>
            <Button size="icon" variant="ghost" onClick={onClose} aria-label="close"><X size={16} /></Button>
          </div>
          {err && <div className="p-4 text-sm text-cancer">{err}</div>}
          {!data && !err && <div className="space-y-3 p-4"><Skeleton className="aspect-square" /><Skeleton className="h-32" /></div>}
          {data && (
            <div className="space-y-4 p-4">
              <div className="relative aspect-square overflow-hidden rounded-lg border border-ink-700">
                {/* eslint-disable-next-line @next/next/no-img-element */}
                <img src={data.image} alt="patch" className="absolute inset-0 h-full w-full object-cover" />
                {pix !== "none" && data.pixel_cams[pix] && (
                  // eslint-disable-next-line @next/next/no-img-element
                  <img src={data.pixel_cams[pix]} alt={pix} className="absolute inset-0 h-full w-full object-cover" style={{ opacity }} />
                )}
                {data.padding && <div className="absolute inset-0 grid place-items-center bg-ink-950/70 text-sm text-fg-muted">padding cell (no tissue)</div>}
              </div>
              <div className="flex flex-wrap gap-1">
                {PIX.map(([k, l]) => (
                  <button key={k} disabled={k !== "none" && !data.pixel_cams[k]} onClick={() => setPix(k)} className={cn("rounded-md border px-2 py-1 text-[11px] transition-colors disabled:opacity-30", pix === k ? "border-accent/60 bg-accent/15 text-accent" : "border-ink-700 text-fg-muted hover:text-fg")}>
                    {l}
                  </button>
                ))}
                <input type="range" min={0} max={1} step={0.05} value={opacity} onChange={(e) => setOpacity(+e.target.value)} className="ml-auto w-20 accent-[#2DD4BF]" aria-label="CAM opacity" />
              </div>
              {data.pixel_cam_note && Object.keys(data.pixel_cams).length === 0 && <div className="text-[11px] text-fg-dim">{data.pixel_cam_note}</div>}
              {data.computed_live && <div className="text-[11px] text-fg-dim">pixel CAMs computed live for this cell</div>}

              <div>
                <div className="panel-title mb-2 flex items-center justify-between">
                  <span>Tissue head</span>
                  {data.gt_tissue && <span className="normal-case tracking-normal">GT: <span className="text-fg">{data.gt_tissue}</span></span>}
                </div>
                <div className="space-y-1">
                  {probs.map(([k, v]) => (
                    <div key={k} className="flex items-center gap-2 text-xs">
                      <span className="w-10 text-fg-muted">{k}</span>
                      <div className="h-2 flex-1 overflow-hidden rounded-full bg-ink-800">
                        <div className="h-full rounded-full" style={{ width: `${v * 100}%`, background: meta?.colors[k] ?? "#2DD4BF" }} />
                      </div>
                      <span className="num w-10 text-right text-fg-dim">{(v * 100).toFixed(0)}%</span>
                    </div>
                  ))}
                </div>
                {mode === "teaching" && meta && (
                  <div className="mt-2 rounded-md border border-accent/20 bg-accent/5 p-2.5 text-xs leading-relaxed text-fg-muted">
                    <span className="font-medium text-accent">{meta.names[data.tissue_pred]}.</span> {meta.teaching[data.tissue_pred]}
                  </div>
                )}
              </div>

              <div>
                <div className="panel-title mb-2">Slide-level saliency at this cell</div>
                <div className="grid grid-cols-2 gap-x-3 gap-y-1 text-xs">
                  {Object.entries(data.saliency).map(([m, v]) => (
                    <div key={m} className="flex justify-between"><span className="text-fg-muted">{METHOD_SHORT[m] ?? m}</span><span className="num">{fmt(v, 2)}</span></div>
                  ))}
                </div>
              </div>

              {data.prototypes && data.prototypes.length > 0 && (
                <div>
                  <div className="panel-title mb-2">This looks like… (nearest training patches)</div>
                  <div className="grid grid-cols-3 gap-2">
                    {data.prototypes.map((p) => (
                      <div key={p.proto} className="overflow-hidden rounded-md border border-ink-700">
                        {/* eslint-disable-next-line @next/next/no-img-element */}
                        <img src={`/static/${p.thumb}`} alt={p.cls} className="aspect-square w-full object-cover" />
                        <div className="flex items-center justify-between px-1.5 py-1 text-[10px]">
                          <Badge tone={p.cls === "TUM" ? "cancer" : "neutral"}>{p.cls}</Badge>
                          <span className="num text-fg-dim">{p.similarity.toFixed(2)}</span>
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              <div>
                <div className="panel-title mb-2">Pathologist feedback</div>
                <div className="grid grid-cols-3 gap-1.5">
                  <Button size="sm" variant="secondary" onClick={() => onFeedback(cell[0], cell[1], "correct")}>✓ Correct</Button>
                  <Button size="sm" variant="danger" onClick={() => onFeedback(cell[0], cell[1], "wrong")}>✗ Wrong</Button>
                  <Button size="sm" variant="outline" className="border-defer/50 text-defer" onClick={() => onFeedback(cell[0], cell[1], "missed")}>Missed tumor</Button>
                </div>
              </div>
            </div>
          )}
        </motion.aside>
      )}
    </AnimatePresence>
  );
}
