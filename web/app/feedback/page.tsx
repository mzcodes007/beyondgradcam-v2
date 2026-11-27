"use client";

import { Download, Trash2 } from "lucide-react";
import Link from "next/link";
import { useEffect, useState } from "react";
import { DecisionPill } from "@/components/case-card";
import { Badge, Button, Card, CardHeader, ErrorBox, Skeleton } from "@/components/ui";
import { api, fmt, type CaseSummary } from "@/lib/api";

interface QItem extends CaseSummary { disputes: number; agreements: number; uncertainty: number; priority: number }
interface Fb { id: number; case_id: string; r: number; c: number; kind: string; note: string | null; created: string }

export default function FeedbackPage() {
  const [q, setQ] = useState<QItem[] | null>(null);
  const [fb, setFb] = useState<Fb[]>([]);
  const [err, setErr] = useState<string | null>(null);
  const load = () => {
    api<{ queue: QItem[] }>("/active-learning").then((r) => setQ(r.queue)).catch((e) => setErr(e.message));
    api<{ items: Fb[] }>("/feedback").then((r) => setFb(r.items.reverse()));
  };
  useEffect(load, []);
  const del = async (id: number) => { await api(`/feedback/${id}`, { method: "DELETE" }); load(); };

  if (err) return <ErrorBox error={err} />;
  return (
    <div className="space-y-5">
      <div className="flex items-end justify-between">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight">Pathologist feedback loop</h1>
          <p className="mt-1 text-sm text-fg-muted">Mark cells in the viewer as <span className="text-benign">attention correct</span>, <span className="text-cancer">wrong</span> or <span className="text-defer">missed tumor</span>. The active-learning queue ranks cases by disputes plus model uncertainty, deferral and OOD flags.</p>
        </div>
        <a href="/api/feedback.csv"><Button variant="secondary"><Download size={14} /> Export CSV</Button></a>
      </div>
      <div className="grid gap-4 xl:grid-cols-[1.4fr_1fr]">
        <Card>
          <CardHeader title="Active-learning queue" />
          {!q ? <Skeleton className="m-4 h-64" /> : (
            <table className="w-full text-sm">
              <thead><tr className="text-[11px] text-fg-dim">{["#", "case", "model", "disputes", "agree", "uncertainty", "priority"].map((h) => <th key={h} className="px-3 py-1.5 text-left font-medium">{h}</th>)}</tr></thead>
              <tbody>
                {q.slice(0, 20).map((c, i) => (
                  <tr key={c.id} className="border-t border-ink-800 hover:bg-ink-800/40">
                    <td className="num px-3 py-1.5 text-fg-dim">{i + 1}</td>
                    <td className="px-3"><Link href={`/case/${c.id}`} className="num text-accent hover:underline">{c.id}</Link> {c.ood && <Badge tone="ood">OOD</Badge>}</td>
                    <td className="px-3"><DecisionPill decision={c.decision} prob={c.prob} /></td>
                    <td className="num px-3 text-cancer">{c.disputes || ""}</td>
                    <td className="num px-3 text-benign">{c.agreements || ""}</td>
                    <td className="px-3"><div className="h-1.5 w-20 overflow-hidden rounded bg-ink-700"><div className="h-full bg-defer" style={{ width: `${c.uncertainty * 100}%` }} /></div></td>
                    <td className="num px-3">{fmt(c.priority, 2)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </Card>
        <Card>
          <CardHeader title={`Recent marks (${fb.length})`} />
          <div className="max-h-[60vh] overflow-y-auto px-3 pb-3">
            {fb.length === 0 && <div className="py-8 text-center text-sm text-fg-dim">No feedback yet. Open a case, click a cell, and use the inspector buttons.</div>}
            {fb.map((f) => (
              <div key={f.id} className="flex items-center gap-2 border-t border-ink-800 py-1.5 text-xs">
                <Badge tone={f.kind === "correct" ? "benign" : f.kind === "wrong" ? "cancer" : "defer"}>{f.kind}</Badge>
                <Link href={`/case/${f.case_id}`} className="num text-fg hover:text-accent">{f.case_id}</Link>
                <span className="num text-fg-dim">({f.r}, {f.c})</span>
                <span className="ml-auto text-fg-dim">{new Date(f.created).toLocaleTimeString()}</span>
                <button onClick={() => del(f.id)} className="text-fg-dim hover:text-cancer" aria-label="delete"><Trash2 size={13} /></button>
              </div>
            ))}
          </div>
        </Card>
      </div>
    </div>
  );
}
