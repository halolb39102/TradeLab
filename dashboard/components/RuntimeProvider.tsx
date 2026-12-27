"use client";

import { createContext, useContext, type ReactNode } from "react";
import { useData, useLiveStream } from "./useData";
import type { RuntimeStatus } from "@/lib/types";

const EMPTY: RuntimeStatus = {
  source: "none",
  generatedAt: "",
  databaseAvailable: false,
  active: false,
  staleAfterSeconds: 90,
  processes: [],
  workflows: [],
  sources: { scanned: 0, inUse: 0, used: 0 },
  cache: { queued: 0, building: 0, completed: 0, entries: [], buildingEntries: [] },
  liveSnapshots: [],
  termination: { state: "idle", detail: "", requestedAt: "", updatedAt: "" },
};

const RuntimeContext = createContext<RuntimeStatus>(EMPTY);

export function RuntimeProvider({ children }: { children: ReactNode }) {
  // A single SSE subscription revalidates every endpoint the instant the backend
  // writes. Status also keeps a slow safety poll so a new run is still found if
  // the stream drops.
  useLiveStream();
  const { data } = useData<RuntimeStatus>("/api/status", true);
  return <RuntimeContext.Provider value={data ?? EMPTY}>{children}</RuntimeContext.Provider>;
}

export function useRuntime() {
  return useContext(RuntimeContext);
}
