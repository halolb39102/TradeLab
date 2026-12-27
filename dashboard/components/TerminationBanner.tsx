"use client";

import clsx from "clsx";
import { Check, Loader2, PowerOff } from "lucide-react";
import { useRuntime } from "./RuntimeProvider";
import { timeAgo } from "@/lib/format";

/**
 * Live shutdown banner. `python bot.py terminate` flips the control flag and this
 * tracks the sequence: requested → draining (storing results) → completed
 * (backend deactivated). Hidden while the system is running normally.
 */
export function TerminationBanner() {
  const runtime = useRuntime();
  const term = runtime.termination;
  if (!term || term.state === "idle") return null;

  const config = {
    requested: {
      tone: "border-viz-warning/50 bg-warn-soft text-warn",
      icon: <Loader2 className="h-4 w-4 animate-spin" />,
      title: "Termination requested",
      body: "Finishing the current full cycle. Both workflows will complete and every result is stored before shutdown.",
    },
    draining: {
      tone: "border-viz-warning/50 bg-warn-soft text-warn",
      icon: <Loader2 className="h-4 w-4 animate-spin" />,
      title: "Storing results and exporting",
      body: "Workflows are complete. Writing strategy conclusions to the spreadsheet, then deactivating the backend.",
    },
    completed: {
      tone: "border-ok/30 bg-ok-soft text-ok",
      icon: <Check className="h-4 w-4" />,
      title: "Backend deactivated",
      body: "The termination sequence finished and all results are stored. The dashboard stays available for review.",
    },
  }[term.state] ?? {
    tone: "border-line bg-subtle text-ink-soft",
    icon: <PowerOff className="h-4 w-4" />,
    title: "Shutdown",
    body: term.detail,
  };

  const stamp = term.updatedAt || term.requestedAt;

  return (
    <div className={clsx("mb-6 flex items-start gap-3 rounded-md border px-4 py-3", config.tone)}>
      <div className="mt-0.5 shrink-0">{config.icon}</div>
      <div className="min-w-0 flex-1 text-[13px]">
        <div className="font-semibold">{config.title}</div>
        <p className="mt-0.5 leading-5 opacity-90">{term.detail || config.body}</p>
        {stamp && <p className="mt-1 text-xs opacity-75">Updated {timeAgo(stamp)}</p>}
      </div>
    </div>
  );
}
