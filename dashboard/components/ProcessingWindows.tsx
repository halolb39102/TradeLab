"use client";

import clsx from "clsx";
import { useData } from "./useData";
import { useRuntime } from "./RuntimeProvider";
import { Card, SectionTitle } from "./ui";
import { fmtInt } from "@/lib/format";
import type { Overview } from "@/lib/types";

const WINDOWS: Array<[keyof Overview["fullyProcessed"], string]> = [
  ["minutes15", "15 min"],
  ["minutes30", "30 min"],
  ["hour1", "1 hour"],
  ["hours24", "24 hours"],
  ["week1", "7 days"],
  ["month1", "Month"],
  ["year1", "Year"],
  ["ytd", "Year to date"],
];

/**
 * Finalized strategies per time window, every window at once: the counts are
 * small and the comparison between windows (is throughput holding up?) is the
 * point, so a dropdown that shows one number at a time hid it.
 */
export function ProcessingWindows() {
  const runtime = useRuntime();
  const { data } = useData<Overview>("/api/overview", runtime.active);
  const values = data?.fullyProcessed;

  return (
    <Card className="p-5 sm:p-6">
      <SectionTitle
        title="Strategies fully processed"
        description="Builds that reached a final verdict, including designed gate rejections, by how recently they finished."
      />
      <div className="grid grid-cols-2 gap-px overflow-hidden rounded-md border border-line bg-line sm:grid-cols-4 xl:grid-cols-8">
        {WINDOWS.map(([key, label]) => {
          const value = values?.[key] ?? 0;
          return (
            <div key={key} className="bg-surface px-3 py-2.5">
              <div className="text-xs text-ink-mute">{label}</div>
              <div className={clsx("mt-0.5 text-lg font-semibold leading-7", value ? "text-ink" : "text-ink-mute")}>
                {fmtInt(value)}
              </div>
            </div>
          );
        })}
      </div>
    </Card>
  );
}
