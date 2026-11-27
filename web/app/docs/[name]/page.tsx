"use client";

import Link from "next/link";
import { useParams } from "next/navigation";
import { useEffect, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { Card, ErrorBox, Skeleton } from "@/components/ui";
import { cn } from "@/lib/utils";

const DOCS = [["MODEL_CARD", "Model Card"], ["DATASHEET", "Datasheet"], ["ARCHITECTURE", "Architecture"], ["DEMO_SCRIPT", "Demo script"]];

export default function Doc() {
  const { name } = useParams<{ name: string }>();
  const [md, setMd] = useState<string | null>(null);
  const [err, setErr] = useState<string | null>(null);
  useEffect(() => {
    setMd(null);
    fetch(`/api/docs-md/${name}`).then(async (r) => (r.ok ? setMd(await r.text()) : setErr(`${r.status}: document not found`))).catch((e) => setErr(String(e)));
  }, [name]);
  return (
    <div className="mx-auto grid max-w-6xl gap-5 md:grid-cols-[200px_1fr]">
      <nav className="space-y-1">
        {DOCS.map(([k, l]) => (
          <Link key={k} href={`/docs/${k}`} className={cn("block rounded-md px-3 py-1.5 text-sm", name === k ? "bg-ink-700 text-fg" : "text-fg-muted hover:text-fg")}>{l}</Link>
        ))}
      </nav>
      {err ? <ErrorBox error={err} /> : !md ? <Skeleton className="h-96" /> : (
        <Card className="p-8 text-[14px] leading-relaxed [&_a]:text-accent [&_code]:rounded [&_code]:bg-ink-800 [&_code]:px-1 [&_code]:font-mono [&_code]:text-[12px] [&_h1]:mb-4 [&_h1]:text-2xl [&_h1]:font-semibold [&_h2]:mb-2 [&_h2]:mt-7 [&_h2]:text-lg [&_h2]:font-semibold [&_h2]:text-accent [&_h3]:mt-4 [&_h3]:font-semibold [&_li]:ml-5 [&_li]:list-disc [&_li]:text-fg-muted [&_p]:my-2 [&_p]:text-fg-muted [&_table]:my-3 [&_table]:w-full [&_table]:text-sm [&_td]:border-t [&_td]:border-ink-800 [&_td]:px-2 [&_td]:py-1.5 [&_th]:px-2 [&_th]:text-left [&_th]:text-fg-dim [&_strong]:text-fg">
          <ReactMarkdown remarkPlugins={[remarkGfm]}>{md}</ReactMarkdown>
        </Card>
      )}
    </div>
  );
}
