"use client";

import { motion } from "framer-motion";
import { AlertTriangle, ArrowRight, ImageUp, Loader2 } from "lucide-react";
import Link from "next/link";
import { useRef, useState } from "react";
import { Badge, Button, Card, CardHeader } from "@/components/ui";
import { fmtPct, type Prototype } from "@/lib/api";
import { useApp } from "@/lib/app-context";
import { cn } from "@/lib/utils";

interface JobState { id: string; status: string; progress: number; message: string; error: string | null; result: any } // eslint-disable-line @typescript-eslint/no-explicit-any

export default function Analyze() {
  const { health, meta } = useApp();
  const [files, setFiles] = useState<File[]>([]);
  const [job, setJob] = useState<JobState | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [drag, setDrag] = useState(false);
  const [cam, setCam] = useState("gradcam");
  const input = useRef<HTMLInputElement>(null);

  const add = (fl: FileList | null) => fl && setFiles((f) => [...f, ...Array.from(fl)].slice(0, 64));

  const run = async () => {
    setErr(null);
    setJob(null);
    const fd = new FormData();
    files.forEach((f) => fd.append("files", f));
    const r = await fetch("/api/analyze", { method: "POST", body: fd });
    const j = await r.json();
    if (!r.ok) return setErr(j.detail ?? "upload failed");
    // progress over Server-Sent Events (falls back to polling if SSE is blocked)
    const es = new EventSource(`/api/jobs/${j.job_id}/events`);
    es.onmessage = (e) => {
      const s = JSON.parse(e.data) as JobState;
      setJob(s);
      if (s.status === "done" || s.status === "error") es.close();
    };
    es.onerror = () => {
      es.close();
      const poll = setInterval(async () => {
        const s = (await (await fetch(`/api/jobs/${j.job_id}`)).json()) as JobState;
        setJob(s);
        if (s.status === "done" || s.status === "error") clearInterval(poll);
      }, 600);
    };
  };

  const res = job?.status === "done" ? job.result : null;
  return (
    <div className="mx-auto max-w-5xl space-y-5">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight">Analyze your own patches</h1>
        <p className="mt-1 text-sm text-fg-muted">Upload 1–64 H&E patches (PNG/JPG/TIF) or a ZIP. One patch runs single-patch analysis (tissue class, pixel saliency, OOD). Several patches are assembled into a mosaic and run through the full MorphSal pipeline.</p>
        {health && !health.live.upload && <div className="mt-3 rounded-lg border border-defer/40 bg-defer/10 px-3 py-2 text-sm text-defer">Live analysis unavailable: {health.live.reason}. Demo cases still work.</div>}
        {health?.live.embedding && <div className="mt-2 text-xs text-fg-dim">embedding via {health.live.embedding}</div>}
      </div>

      <div
        onDragOver={(e) => { e.preventDefault(); setDrag(true); }}
        onDragLeave={() => setDrag(false)}
        onDrop={(e) => { e.preventDefault(); setDrag(false); add(e.dataTransfer.files); }}
        onClick={() => input.current?.click()}
        className={cn("grid cursor-pointer place-items-center rounded-2xl border-2 border-dashed px-6 py-12 text-center transition-all", drag ? "border-accent bg-accent/5" : "border-ink-600 hover:border-ink-500 bg-ink-900/40")}
      >
        <input ref={input} type="file" multiple accept=".png,.jpg,.jpeg,.tif,.tiff,.zip" className="hidden" onChange={(e) => add(e.target.files)} />
        <ImageUp className="text-accent" size={34} />
        <div className="mt-3 text-sm">Drop patches here or <span className="text-accent">browse</span></div>
        <div className="mt-1 text-xs text-fg-dim">{files.length ? `${files.length} file(s) selected` : "max 64 patches · images are resized to 224×224"}</div>
      </div>

      {files.length > 0 && (
        <div className="flex items-center gap-3">
          <div className="flex flex-1 gap-1.5 overflow-x-auto">
            {files.slice(0, 24).map((f, i) => <Badge key={i}>{f.name}</Badge>)}
            {files.length > 24 && <Badge>+{files.length - 24}</Badge>}
          </div>
          <Button variant="ghost" onClick={() => { setFiles([]); setJob(null); }}>Clear</Button>
          <Button onClick={run} disabled={job?.status === "running" || job?.status === "queued"}>Run analysis <ArrowRight size={14} /></Button>
        </div>
      )}
      {err && <div className="rounded-lg border border-cancer/40 bg-cancer/10 px-3 py-2 text-sm text-cancer">{err}</div>}

      {job && job.status !== "done" && (
        <Card className="p-4">
          <div className="mb-2 flex items-center justify-between text-sm">
            <span className="flex items-center gap-2">{job.status === "error" ? <AlertTriangle className="text-cancer" size={16} /> : <Loader2 className="animate-spin text-accent" size={16} />}{job.status === "error" ? job.error : job.message}</span>
            <span className="num text-fg-dim">{Math.round(job.progress * 100)}%</span>
          </div>
          <div className="h-2 overflow-hidden rounded-full bg-ink-700"><motion.div className="h-full bg-accent" animate={{ width: `${job.progress * 100}%` }} /></div>
        </Card>
      )}

      {res?.kind === "mosaic" && (
        <Card className="flex items-center justify-between p-5">
          <div><div className="font-medium">Mosaic analysed</div><div className="text-sm text-fg-muted">Full evidence (maps, concepts, biomarkers, counterfactual, report) is ready.</div></div>
          <Link href={`/case/${res.case_id}`}><Button>Open in viewer <ArrowRight size={14} /></Button></Link>
        </Card>
      )}

      {res?.kind === "patch" && (
        <div className="grid gap-4 md:grid-cols-[320px_1fr]">
          <Card className="overflow-hidden">
            <div className="relative aspect-square">
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img src={res.image} alt="patch" className="absolute inset-0 h-full w-full object-cover" />
              {/* eslint-disable-next-line @next/next/no-img-element */}
              {res.pixel_cams[cam] && <img src={res.pixel_cams[cam]} alt={cam} className="absolute inset-0 h-full w-full object-cover opacity-80" />}
            </div>
            <div className="flex flex-wrap gap-1 p-2">
              {["none", ...Object.keys(res.pixel_cams)].map((k) => (
                <button key={k} onClick={() => setCam(k)} className={cn("rounded px-2 py-0.5 text-[11px]", cam === k ? "bg-accent/20 text-accent" : "text-fg-muted")}>{k}</button>
              ))}
            </div>
            {res.pixel_cam_note && <div className="px-3 pb-3 text-[11px] text-fg-dim">{res.pixel_cam_note}</div>}
          </Card>
          <div className="space-y-4">
            <Card className="p-4">
              <div className="flex items-center gap-3">
                <div className="text-lg font-semibold" style={{ color: meta?.colors[res.tissue_pred] }}>{meta?.names[res.tissue_pred] ?? res.tissue_pred}</div>
                {res.ood ? <Badge tone="ood"><AlertTriangle size={11} /> OOD (energy {res.energy.toFixed(2)} &gt; {res.energy_threshold.toFixed(2)})</Badge> : <Badge tone="benign">in distribution</Badge>}
              </div>
              <div className="mt-3 space-y-1">
                {Object.entries(res.tissue_probs as Record<string, number>).sort((a, b) => b[1] - a[1]).map(([k, v]) => (
                  <div key={k} className="flex items-center gap-2 text-xs">
                    <span className="w-10 text-fg-muted">{k}</span>
                    <div className="h-2 flex-1 overflow-hidden rounded-full bg-ink-800"><div className="h-full" style={{ width: `${v * 100}%`, background: meta?.colors[k] }} /></div>
                    <span className="num w-10 text-right text-fg-dim">{fmtPct(v)}</span>
                  </div>
                ))}
              </div>
            </Card>
            {res.prototypes?.length > 0 && (
              <Card>
                <CardHeader title="Nearest training patches" />
                <div className="grid grid-cols-6 gap-2 px-4 pb-4">
                  {(res.prototypes as Prototype[]).map((p) => (
                    <div key={p.proto} className="overflow-hidden rounded border border-ink-700">
                      {/* eslint-disable-next-line @next/next/no-img-element */}
                      <img src={`/static/${p.thumb}`} alt={p.cls} className="aspect-square w-full object-cover" />
                      <div className="px-1 py-0.5 text-center text-[10px] text-fg-muted">{p.cls} · {p.similarity.toFixed(2)}</div>
                    </div>
                  ))}
                </div>
              </Card>
            )}
            <div className="text-xs font-medium text-defer">{res.disclaimer}</div>
          </div>
        </div>
      )}
    </div>
  );
}
