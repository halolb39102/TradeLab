"use client";

import type { ReactNode } from "react";
import { useData } from "./useData";
import { useRuntime } from "./RuntimeProvider";
import { MetricLabel } from "./ui";
import { fmtInt, fmtNum, fmtSignedPct, fmtTokens } from "@/lib/format";
import type { Overview } from "@/lib/types";

/** "51.7% of tested" — the share of the previous stage that made it through. */
function share(passed: number, entering: number, of: string): string {
  if (!entering) return "no entrants yet";
  return `${((passed / entering) * 100).toFixed(1)}% of ${of}`;
}

export function Header() {
  const runtime = useRuntime();
  const { data } = useData<Overview>("/api/overview", runtime.active);
  const tested = data?.strategiesEvaluated ?? 0;
  const viable = data?.passedViabilityGate ?? 0;
  const alpha = data?.passedAlphaGate ?? 0;
  const survivors = data?.passedGate ?? 0;
  // Best Sharpe/return are taken over accepted strategies only; with none
  // accepted they are not measurements, so they render as a dash.
  const hasAccepted = survivors > 0;

  return (
    <header className="mb-6">
      <h1 className="text-xl font-semibold tracking-tight text-ink">Overview</h1>
      <p className="mt-1 max-w-3xl text-sm text-ink-soft">
        {fmtInt(tested)} strategies tested on {fmtInt(data?.symbolsCovered ?? 0)} symbols. A strategy
        counts as a survivor only after clearing viability, the out-of-sample alpha gate, and
        confirmation on data no builder has seen.
      </p>

      <div className="mt-5 grid gap-px overflow-hidden rounded-md border border-line bg-line sm:grid-cols-2 lg:grid-cols-4">
        <Kpi label="Strategies tested" value={fmtInt(tested)} sub="entered the builder baton" />
        <Kpi label="Passed viability gate" value={fmtInt(viable)} sub={share(viable, tested, "tested")} />
        <Kpi label="Passed alpha gate" value={fmtInt(alpha)} sub={share(alpha, viable, "viable")} />
        <Kpi label="Survivors" value={fmtInt(survivors)} sub={share(survivors, alpha, "alpha-gate passes")} />
      </div>
      <div className="mt-3 grid gap-px overflow-hidden rounded-md border border-line bg-line sm:grid-cols-3">
        <Kpi
          label="Best OOS Sharpe"
          value={hasAccepted ? fmtNum(data?.bestOosSharpe ?? 0) : "—"}
          sub={hasAccepted ? "among survivors" : "no survivor yet"}
        />
        <Kpi
          label="Best OOS return"
          value={hasAccepted ? fmtSignedPct(data?.bestOosReturnPct ?? 0) : "—"}
          sub={hasAccepted ? "among survivors" : "no survivor yet"}
        />
        <Kpi
          label="Builder iterations"
          value={fmtInt(data?.builderIterations ?? 0)}
          sub={`${fmtTokens(data?.tokensSpent ?? 0)} Gemini tokens spent`}
        />
      </div>
    </header>
  );
}

function Kpi({ label, value, sub }: { label: string; value: ReactNode; sub: string }) {
  return (
    <div className="bg-surface px-4 py-3.5">
      <MetricLabel label={label} className="text-xs text-ink-mute" />
      <div className="mt-1 text-2xl font-semibold leading-8 text-ink">{value}</div>
      <div className="mt-0.5 truncate text-xs text-ink-mute">{sub}</div>
    </div>
  );
}
