"use client";

import { useRuntime } from "./RuntimeProvider";

/** Non-blocking status note: historical pages remain fully usable while idle. */
export function BackendNotice() {
  const runtime = useRuntime();
  if (runtime.active) return null;
  return (
    <div className="border-b border-line bg-warn-soft px-4 py-2 text-[13px] text-warn sm:px-6 lg:px-8">
      <div className="mx-auto max-w-[1400px]">
        <strong className="font-semibold">The research backend is not running.</strong>{" "}
        {runtime.databaseAvailable
          ? "Showing stored results from results.db; live updates resume when the loop starts."
          : "No results database was found either, so there is nothing to show yet."}
      </div>
    </div>
  );
}
