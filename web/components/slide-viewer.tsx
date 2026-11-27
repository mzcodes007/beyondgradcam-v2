"use client";

import type OpenSeadragon from "openseadragon";
import { forwardRef, useEffect, useImperativeHandle, useRef, useState } from "react";
import { paintBoundaries, paintHeat, paintTissue } from "@/lib/colormap";

export interface Layers {
  heat?: { map: number[][]; cmap: string; opacity: number } | null;
  tissue?: { map: number[][]; colors: string[]; opacity: number } | null;
  boundaries?: number[][] | null;
  highlight?: [number, number][] | null;
  selected?: [number, number] | null;
  marks?: { r: number; c: number; kind: string }[];
  padMask?: boolean[][];
}

export interface ViewerHandle {
  viewer: OpenSeadragon.Viewer | null;
  home: () => void;
}

interface Props {
  url: string;
  grid: number;
  layers: Layers;
  onCellClick?: (r: number, c: number) => void;
  onHover?: (cell: [number, number] | null) => void;
  onReady?: (v: OpenSeadragon.Viewer) => void;
  className?: string;
}

export const SlideViewer = forwardRef<ViewerHandle, Props>(function SlideViewer({ url, grid, layers, onCellClick, onHover, onReady, className }, ref) {
  const host = useRef<HTMLDivElement>(null);
  const viewerRef = useRef<OpenSeadragon.Viewer | null>(null);
  const heatCv = useRef<HTMLCanvasElement | null>(null);
  const tissueCv = useRef<HTMLCanvasElement | null>(null);
  const lineCv = useRef<HTMLCanvasElement | null>(null);
  const cb = useRef({ onCellClick, onHover, grid });
  cb.current = { onCellClick, onHover, grid };
  const [ready, setReady] = useState(false);

  useImperativeHandle(ref, () => ({ viewer: viewerRef.current, home: () => viewerRef.current?.viewport.goHome() }), [ready]);

  useEffect(() => {
    let destroyed = false;
    let viewer: OpenSeadragon.Viewer | null = null;
    import("openseadragon").then(({ default: OSD }) => {
      if (destroyed || !host.current) return;
      viewer = OSD({
        element: host.current,
        tileSources: { type: "image", url, buildPyramid: true } as unknown as OpenSeadragon.TileSourceOptions,
        showNavigationControl: false,
        animationTime: 0.55,
        springStiffness: 9,
        maxZoomPixelRatio: 4,
        minZoomLevel: 0.6,
        visibilityRatio: 0.6,
        gestureSettingsMouse: { clickToZoom: false, dblClickToZoom: true, scrollToZoom: true } as OpenSeadragon.GestureSettings,
        showNavigator: true,
        navigatorPosition: "BOTTOM_RIGHT",
        navigatorSizeRatio: 0.14,
        crossOriginPolicy: "Anonymous",
      });
      viewerRef.current = viewer;
      viewer.addHandler("open", () => {
        const wrap = document.createElement("div");
        wrap.style.position = "relative";
        const mk = (cls: string) => {
          const cv = document.createElement("canvas");
          cv.className = `heat-canvas ${cls}`;
          cv.style.position = "absolute";
          cv.style.inset = "0";
          wrap.appendChild(cv);
          return cv;
        };
        tissueCv.current = mk("pixelated");
        heatCv.current = mk("");
        lineCv.current = mk("");
        viewer!.addOverlay({ element: wrap, location: new OSD.Rect(0, 0, 1, 1) });
        setReady(true);
        onReady?.(viewer!);
      });
      viewer.addHandler("canvas-click", (e: OpenSeadragon.CanvasClickEvent) => {
        if (!e.quick) return;
        const p = viewer!.viewport.pointFromPixel(e.position);
        const G = cb.current.grid;
        const c = Math.floor(p.x * G);
        const r = Math.floor(p.y * G);
        if (r >= 0 && r < G && c >= 0 && c < G) cb.current.onCellClick?.(r, c);
      });
      new OSD.MouseTracker({
        element: viewer.container,
        moveHandler: (e) => {
          const pos = (e as unknown as { position: OpenSeadragon.Point }).position;
          const p = viewer!.viewport.pointFromPixel(pos);
          const G = cb.current.grid;
          const c = Math.floor(p.x * G);
          const r = Math.floor(p.y * G);
          cb.current.onHover?.(r >= 0 && r < G && c >= 0 && c < G ? [r, c] : null);
        },
        leaveHandler: () => cb.current.onHover?.(null),
      });
    });
    return () => {
      destroyed = true;
      viewer?.destroy();
      viewerRef.current = null;
      setReady(false);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [url]);

  // repaint overlays whenever layers change
  useEffect(() => {
    if (!ready) return;
    const h = heatCv.current;
    if (h) {
      if (layers.heat) paintHeat(h, layers.heat.map, layers.heat.cmap, layers.heat.opacity, layers.padMask);
      else h.getContext("2d")?.clearRect(0, 0, h.width, h.height);
    }
    const t = tissueCv.current;
    if (t) {
      if (layers.tissue) paintTissue(t, layers.tissue.map, layers.tissue.colors, layers.tissue.opacity);
      else t.getContext("2d")?.clearRect(0, 0, t.width, t.height);
    }
    if (lineCv.current) {
      // a uniform map draws no boundaries but keeps the G×G geometry for highlights / selection
      const tm = layers.boundaries ?? Array.from({ length: grid }, () => Array(grid).fill(0));
      paintBoundaries(lineCv.current, tm, layers.highlight ?? null, layers.selected ?? null, layers.marks ?? []);
    }
  }, [ready, layers, grid]);

  return <div ref={host} className={className ?? "h-full w-full"} />;
});

/** Two synchronised viewers with a draggable curtain divider. */
export function CompareViewer({
  url,
  grid,
  left,
  right,
  leftLabel,
  rightLabel,
  onCellClick,
}: {
  url: string;
  grid: number;
  left: Layers;
  right: Layers;
  leftLabel: string;
  rightLabel: string;
  onCellClick?: (r: number, c: number) => void;
}) {
  const [split, setSplit] = useState(50);
  const box = useRef<HTMLDivElement>(null);
  const viewers = useRef<(OpenSeadragon.Viewer | null)[]>([null, null]);
  const lock = useRef(false);

  const link = (i: number) => (v: OpenSeadragon.Viewer) => {
    viewers.current[i] = v;
    v.addHandler("viewport-change", () => {
      const other = viewers.current[1 - i];
      if (!other || lock.current) return;
      lock.current = true;
      other.viewport.zoomTo(v.viewport.getZoom(), undefined, true);
      other.viewport.panTo(v.viewport.getCenter(), true);
      lock.current = false;
    });
  };

  const drag = (e: React.PointerEvent) => {
    const el = box.current;
    if (!el) return;
    (e.target as HTMLElement).setPointerCapture(e.pointerId);
    const move = (ev: PointerEvent) => {
      const r = el.getBoundingClientRect();
      setSplit(Math.min(95, Math.max(5, ((ev.clientX - r.left) / r.width) * 100)));
    };
    const up = () => {
      window.removeEventListener("pointermove", move);
      window.removeEventListener("pointerup", up);
    };
    window.addEventListener("pointermove", move);
    window.addEventListener("pointerup", up);
  };

  return (
    <div ref={box} className="relative h-full w-full select-none">
      <div className="absolute inset-0">
        <SlideViewer url={url} grid={grid} layers={left} onCellClick={onCellClick} onReady={link(0)} />
      </div>
      <div className="absolute inset-0" style={{ clipPath: `inset(0 0 0 ${split}%)` }}>
        <SlideViewer url={url} grid={grid} layers={right} onCellClick={onCellClick} onReady={link(1)} />
      </div>
      <div className="pointer-events-none absolute left-3 top-3 rounded-md bg-ink-950/80 px-2 py-1 text-xs font-medium text-fg backdrop-blur">{leftLabel}</div>
      <div className="pointer-events-none absolute right-3 top-3 rounded-md bg-ink-950/80 px-2 py-1 text-xs font-medium text-accent backdrop-blur">{rightLabel}</div>
      <div className="absolute inset-y-0 z-10 w-0" style={{ left: `${split}%` }}>
        <div className="absolute inset-y-0 -left-px w-0.5 bg-accent shadow-glow" />
        <div onPointerDown={drag} className="absolute top-1/2 -left-4 grid h-8 w-8 -translate-y-1/2 cursor-ew-resize place-items-center rounded-full border border-accent bg-ink-950 text-accent shadow-glow">
          ⇔
        </div>
      </div>
    </div>
  );
}
