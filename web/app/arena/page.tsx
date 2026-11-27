"use client";

import { AnimatePresence, motion } from "framer-motion";
import { Equal, Trophy } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { Button, Card, CardHeader, ErrorBox, Skeleton } from "@/components/ui";
import { api, fmt } from "@/lib/api";
import { paintHeat } from "@/lib/colormap";

interface Pair { pair_id: string; case_id: string; grid: number; mosaic: string; A: number[][]; B: number[][]; question: string }
interface Board { n_votes: number; leaderboard: { method: string; label: string; win_rate: number; n_votes: number; bt_strength: number }[] }

function MapPanel({ pair, side }: { pair: Pair; side: "A" | "B" }) {
  const cv = useRef<HTMLCanvasElement>(null);
  useEffect(() => { if (cv.current) paintHeat(cv.current, pair[side], "inferno", 0.72); }, [pair, side]);
  return (
    <div className="relative aspect-square overflow-hidden rounded-xl border border-ink-700 bg-black">
      {/* eslint-disable-next-line @next/next/no-img-element */}
      <img src={pair.mosaic} alt="slide" className="absolute inset-0 h-full w-full object-cover" />
      <canvas ref={cv} className="absolute inset-0 h-full w-full" />
      <div className="absolute left-3 top-3 grid h-9 w-9 place-items-center rounded-lg bg-ink-950/85 text-lg font-bold text-accent backdrop-blur">{side}</div>
    </div>
  );
}

export default function Arena() {
  const [pair, setPair] = useState<Pair | null>(null);
  const [board, setBoard] = useState<Board | null>(null);
  const [reveal, setReveal] = useState<{ A: string; B: string; winner: string } | null>(null);
  const [err, setErr] = useState<string | null>(null);

  const next = useCallback(() => {
    setReveal(null);
    api<Pair>("/arena").then(setPair).catch((e) => setErr(e.message));
    api<Board>("/arena/stats").then(setBoard).catch(() => {});
  }, []);
  useEffect(next, [next]);

  const vote = async (choice: "A" | "B" | "tie") => {
    if (!pair || reveal) return;
    const r = await api<{ revealed: { A: string; B: string }; winner: string }>("/arena", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ pair_id: pair.pair_id, choice }) });
    setReveal({ ...r.revealed, winner: r.winner });
    api<Board>("/arena/stats").then(setBoard);
  };

  useEffect(() => {
    const k = (e: KeyboardEvent) => {
      if (e.key === "a" || e.key === "ArrowLeft") vote("A");
      else if (e.key === "b" || e.key === "ArrowRight") vote("B");
      else if (e.key === "t" || e.key === "ArrowDown") vote("tie");
      else if (e.key === "Enter" || e.key === " ") reveal && next();
    };
    window.addEventListener("keydown", k);
    return () => window.removeEventListener("keydown", k);
  });

  if (err) return <ErrorBox error={err} />;
  return (
    <div className="grid gap-5 xl:grid-cols-[1fr_360px]">
      <div className="space-y-4">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight">Explanation Arena</h1>
          <p className="mt-1 text-sm text-fg-muted">A blind mini user study. Two anonymised saliency maps of the same slide are shown (random methods, random sides). {pair?.question}</p>
        </div>
        {!pair ? <div className="grid grid-cols-2 gap-4"><Skeleton className="aspect-square" /><Skeleton className="aspect-square" /></div> : (
          <>
            <div className="grid grid-cols-2 gap-4">
              {(["A", "B"] as const).map((s) => (
                <div key={s} className="space-y-2">
                  <MapPanel pair={pair} side={s} />
                  <AnimatePresence>
                    {reveal && (
                      <motion.div initial={{ opacity: 0, y: -6 }} animate={{ opacity: 1, y: 0 }} className={`rounded-lg border px-3 py-2 text-center text-sm font-medium ${reveal.winner === reveal[s] ? "border-accent/60 bg-accent/10 text-accent" : "border-ink-700 text-fg-muted"}`}>
                        {s} was <b>{reveal[s]}</b>
                      </motion.div>
                    )}
                  </AnimatePresence>
                </div>
              ))}
            </div>
            <div className="flex items-center justify-center gap-3">
              {!reveal ? (
                <>
                  <Button size="lg" onClick={() => vote("A")}>A is better <span className="kbd ml-1">a</span></Button>
                  <Button size="lg" variant="secondary" onClick={() => vote("tie")}><Equal size={16} /> Tie <span className="kbd ml-1">t</span></Button>
                  <Button size="lg" onClick={() => vote("B")}>B is better <span className="kbd ml-1">b</span></Button>
                </>
              ) : (
                <Button size="lg" variant="outline" onClick={next}>Next pair <span className="kbd ml-1">enter</span></Button>
              )}
            </div>
          </>
        )}
      </div>
      <Card className="h-fit">
        <CardHeader title={<span className="flex items-center gap-1.5"><Trophy size={12} /> Live leaderboard</span>} right={<span className="num text-xs text-fg-dim">{board?.n_votes ?? 0} votes</span>} />
        <div className="px-4 pb-4">
          {!board || board.leaderboard.length === 0 ? <div className="py-6 text-center text-sm text-fg-dim">No votes yet. Be the first!</div> : (
            <table className="w-full text-sm">
              <thead><tr className="text-[11px] text-fg-dim"><th className="py-1 text-left font-medium">#</th><th className="text-left font-medium">method</th><th className="text-right font-medium">win-rate</th><th className="text-right font-medium">BT</th><th className="text-right font-medium">n</th></tr></thead>
              <tbody>
                {board.leaderboard.map((r, i) => (
                  <motion.tr layout key={r.method} className={`border-t border-ink-800 ${r.method === "morphsal" ? "text-accent" : ""}`}>
                    <td className="num py-1.5 text-fg-dim">{i + 1}</td><td>{r.label}</td>
                    <td className="num text-right">{fmt(r.win_rate, 2)}</td><td className="num text-right">{fmt(r.bt_strength, 2)}</td><td className="num text-right text-fg-dim">{r.n_votes}</td>
                  </motion.tr>
                ))}
              </tbody>
            </table>
          )}
          <p className="mt-3 text-[11px] text-fg-dim">Bradley–Terry log-strengths are fitted live from all pairwise votes. Votes are stored in SQLite and also appear as Table 8 in RESULTS_FOR_REPORT.md.</p>
        </div>
      </Card>
    </div>
  );
}
