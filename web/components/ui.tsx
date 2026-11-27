"use client";

import * as SliderPrimitive from "@radix-ui/react-slider";
import * as TabsPrimitive from "@radix-ui/react-tabs";
import * as TooltipPrimitive from "@radix-ui/react-tooltip";
import { cva, type VariantProps } from "class-variance-authority";
import { forwardRef, type ButtonHTMLAttributes, type HTMLAttributes, type ReactNode } from "react";
import { cn } from "@/lib/utils";

// ----------------------------------------------------------------- Button
const buttonVariants = cva(
  "inline-flex items-center justify-center gap-1.5 whitespace-nowrap rounded-lg text-sm font-medium transition-all focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent/60 disabled:pointer-events-none disabled:opacity-40",
  {
    variants: {
      variant: {
        default: "bg-accent text-ink-950 hover:bg-accent-glow shadow-glow",
        secondary: "bg-ink-700 text-fg hover:bg-ink-600 border border-ink-600",
        ghost: "text-fg-muted hover:text-fg hover:bg-ink-700/60",
        outline: "border border-ink-600 text-fg hover:border-accent/60 hover:text-accent",
        danger: "bg-cancer/15 text-cancer border border-cancer/40 hover:bg-cancer/25",
      },
      size: { sm: "h-8 px-2.5 text-xs", md: "h-9 px-3.5", lg: "h-11 px-5 text-base", icon: "h-8 w-8" },
    },
    defaultVariants: { variant: "default", size: "md" },
  },
);

export interface ButtonProps extends ButtonHTMLAttributes<HTMLButtonElement>, VariantProps<typeof buttonVariants> {
  active?: boolean;
}

export const Button = forwardRef<HTMLButtonElement, ButtonProps>(({ className, variant, size, active, ...p }, ref) => (
  <button ref={ref} className={cn(buttonVariants({ variant, size }), active && "bg-accent/15 text-accent border-accent/50", className)} {...p} />
));
Button.displayName = "Button";

// ----------------------------------------------------------------- Card / Badge / Skeleton
export function Card({ className, ...p }: HTMLAttributes<HTMLDivElement>) {
  return <div className={cn("panel", className)} {...p} />;
}

export function CardHeader({ title, right, className }: { title: ReactNode; right?: ReactNode; className?: string }) {
  return (
    <div className={cn("flex items-center justify-between px-4 pt-3.5 pb-2", className)}>
      <div className="panel-title">{title}</div>
      {right}
    </div>
  );
}

const badgeTone: Record<string, string> = {
  cancer: "bg-cancer/15 text-cancer border-cancer/40",
  benign: "bg-benign/15 text-benign border-benign/40",
  defer: "bg-defer/15 text-defer border-defer/40",
  ood: "bg-ood/15 text-ood border-ood/40",
  neutral: "bg-ink-700 text-fg-muted border-ink-600",
  accent: "bg-accent/15 text-accent border-accent/40",
};

export function Badge({ tone = "neutral", className, children }: { tone?: keyof typeof badgeTone | string; className?: string; children: ReactNode }) {
  return (
    <span className={cn("inline-flex items-center gap-1 rounded-md border px-1.5 py-0.5 text-[11px] font-medium", badgeTone[tone] ?? badgeTone.neutral, className)}>
      {children}
    </span>
  );
}

export function Skeleton({ className }: { className?: string }) {
  return (
    <div className={cn("relative overflow-hidden rounded-lg bg-ink-800", className)}>
      <div className="absolute inset-0 -translate-x-full animate-shimmer bg-gradient-to-r from-transparent via-white/5 to-transparent" />
    </div>
  );
}

// ----------------------------------------------------------------- Slider
export function Slider({ value, onChange, min = 0, max = 1, step = 0.01, className }: { value: number; onChange: (v: number) => void; min?: number; max?: number; step?: number; className?: string }) {
  return (
    <SliderPrimitive.Root className={cn("relative flex h-5 w-full touch-none select-none items-center", className)} value={[value]} min={min} max={max} step={step} onValueChange={(v) => onChange(v[0])}>
      <SliderPrimitive.Track className="relative h-1 w-full grow overflow-hidden rounded-full bg-ink-600">
        <SliderPrimitive.Range className="absolute h-full bg-accent" />
      </SliderPrimitive.Track>
      <SliderPrimitive.Thumb className="block h-3.5 w-3.5 rounded-full border-2 border-accent bg-ink-950 shadow focus:outline-none focus:ring-2 focus:ring-accent/50" aria-label="value" />
    </SliderPrimitive.Root>
  );
}

// ----------------------------------------------------------------- Tabs
export const Tabs = TabsPrimitive.Root;
export function TabsList({ className, ...p }: TabsPrimitive.TabsListProps) {
  return <TabsPrimitive.List className={cn("flex gap-1 rounded-lg border border-ink-700 bg-ink-900 p-1", className)} {...p} />;
}
export function TabsTrigger({ className, ...p }: TabsPrimitive.TabsTriggerProps) {
  return (
    <TabsPrimitive.Trigger
      className={cn("flex-1 whitespace-nowrap rounded-md px-2.5 py-1.5 text-xs font-medium text-fg-muted transition-colors hover:text-fg data-[state=active]:bg-ink-700 data-[state=active]:text-fg data-[state=active]:shadow", className)}
      {...p}
    />
  );
}
export const TabsContent = TabsPrimitive.Content;

// ----------------------------------------------------------------- Tooltip
export function Tip({ content, children, side = "top" }: { content: ReactNode; children: ReactNode; side?: "top" | "bottom" | "left" | "right" }) {
  return (
    <TooltipPrimitive.Provider delayDuration={150}>
      <TooltipPrimitive.Root>
        <TooltipPrimitive.Trigger asChild>{children}</TooltipPrimitive.Trigger>
        <TooltipPrimitive.Portal>
          <TooltipPrimitive.Content side={side} sideOffset={6} className="z-50 max-w-xs rounded-lg border border-ink-600 bg-ink-800 px-3 py-2 text-xs leading-relaxed text-fg shadow-panel">
            {content}
            <TooltipPrimitive.Arrow className="fill-ink-800" />
          </TooltipPrimitive.Content>
        </TooltipPrimitive.Portal>
      </TooltipPrimitive.Root>
    </TooltipPrimitive.Provider>
  );
}

export function Stat({ label, value, sub, tone }: { label: ReactNode; value: ReactNode; sub?: ReactNode; tone?: string }) {
  return (
    <div className="rounded-lg border border-ink-700 bg-ink-900/70 px-3 py-2.5">
      <div className="text-[11px] text-fg-dim">{label}</div>
      <div className={cn("num mt-0.5 text-xl font-semibold", tone)}>{value}</div>
      {sub && <div className="mt-0.5 text-[11px] text-fg-muted">{sub}</div>}
    </div>
  );
}

export function ErrorBox({ error }: { error: string }) {
  return (
    <div className="panel border-cancer/40 p-4 text-sm text-cancer">
      <div className="font-semibold">Could not reach the MorphSal API</div>
      <div className="mt-1 text-fg-muted">{error}</div>
      <div className="mt-2 text-xs text-fg-dim">Start it with <span className="kbd">python tasks.py api</span> (port 8000).</div>
    </div>
  );
}
