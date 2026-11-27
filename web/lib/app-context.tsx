"use client";

import { createContext, useContext, useEffect, useState, type ReactNode } from "react";
import { api, type Health, type Meta } from "./api";

export type Mode = "clinician" | "researcher" | "teaching";

interface Ctx {
  mode: Mode;
  setMode: (m: Mode) => void;
  health: Health | null;
  meta: Meta | null;
  apiError: string | null;
}

const AppCtx = createContext<Ctx>({ mode: "clinician", setMode: () => {}, health: null, meta: null, apiError: null });

export function AppProvider({ children }: { children: ReactNode }) {
  const [mode, setModeState] = useState<Mode>("clinician");
  const [health, setHealth] = useState<Health | null>(null);
  const [meta, setMeta] = useState<Meta | null>(null);
  const [apiError, setApiError] = useState<string | null>(null);

  useEffect(() => {
    const saved = window.localStorage.getItem("morphsal-mode") as Mode | null;
    if (saved) setModeState(saved);
    Promise.all([api<Health>("/health"), api<Meta>("/meta")])
      .then(([h, m]) => { setHealth(h); setMeta(m); })
      .catch((e) => setApiError(String(e.message ?? e)));
  }, []);

  const setMode = (m: Mode) => {
    setModeState(m);
    window.localStorage.setItem("morphsal-mode", m);
  };

  return <AppCtx.Provider value={{ mode, setMode, health, meta, apiError }}>{children}</AppCtx.Provider>;
}

export const useApp = () => useContext(AppCtx);
