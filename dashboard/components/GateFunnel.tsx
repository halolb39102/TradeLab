"use client";

import { ChevronRight } from "lucide-react";
import { useRuntime } from "./RuntimeProvider";
import { useData } from "./useData";
import { Card, SectionTitle } from "./ui";
import { fmtInt } from "@/lib/format";
import type { GateStep, Overview } from "@/lib/types";

export function GateFunnel() {
  const runtime = useRuntime();
  const { data } = useData<Overview>("/api/overview", runtime.active);
  const steps = data?.gateFunnel ?? [];
  const entering = data?.strategiesEvaluated ?? 0;
  if (!steps.length) return null;

  // Each step declares which named gate owns it, so the grouping can never drift
  // from the ladder in lib/db.ts when checks are added or reordered.
  const gateOne = steps.filter((step) => step.gate === 1);
  const gateTwo = steps.filter((step) => step.gate === 2);
  const gateThree = steps.filter((step) => step.gate === 3);
  // The cumulative survivor count is the last COLUMN-backed step; the robustness
  // analysis checks that follow it are a per-check breakdown, not a running total.
  const lastCumulative = (list: GateStep[]) =>
    [...list].reverse().find((step) => step.source === "column")?.passed;
  const viable = data?.passedViabilityGate ?? lastCumulative(gateOne) ?? 0;
  const alpha = data?.passedAlphaGate ?? lastCumulative(gateTwo) ?? 0;
  const survivors = data?.passedGate ?? lastCumulative(gateThree) ?? 0;
  const survivalRate = entering ? (survivors / entering) * 100 : 0;

  return (
    <Card className="overflow-hidden">
      <div className="px-5 pt-5 sm:px-6 sm:pt-6">
        <SectionTitle
          title="Selection funnel"
          description="Three gates in order; each only sees what the one before it passed. Open a gate for every check it runs, its exact threshold, and where strategies stopped."
          right={
            <span className="text-[13px] text-ink-soft">
              <span className="font-semibold text-ink">{fmtInt(survivors)}</span> of {fmtInt(entering)} survived
              ({survivalRate.toFixed(2)}%)
            </span>
          }
        />
      </div>
      <div className="border-t border-line">
        <GateDisclosure
          number={1}
          title="Viability"
          question="Did the article become a strategy that runs at all?"
          explainer="The build gate. A research article is turned into a mechanical specification, then into code that runs only inside the sandbox. To clear it the strategy has to compile, run to completion, produce a scored baseline backtest, and survive Cycle 1 of the builder loop without being stopped early. No financial quality is judged here."
          passed={viable}
          entering={entering}
          steps={gateOne}
        />
        <GateDisclosure
          number={2}
          title="Alpha gate"
          question="Is the out-of-sample result real, survivable, and better than holding the assets?"
          explainer="The out-of-sample gate, and the one that rejects almost everything. Every check is measured on data the builders never optimized against, after commission and slippage: that the strategy made money and made it per unit of risk, that the risk was survivable, that there were enough trades and little enough in-sample decay for the numbers to mean anything, and that it beat buy-and-hold of the same assets."
          passed={alpha}
          entering={viable}
          steps={gateTwo}
        />
        <GateDisclosure
          number={3}
          title="Confirmation"
          question="Does it still hold on data nothing has touched?"
          explainer="The evidence gate. With code and parameters frozen, the holdout and then the global lockbox are each opened exactly once, and a finalist robustness analysis re-tests the strategy under doubled costs, delayed execution, shifted parameters, walk-forward windows and thousands of resampled Monte Carlo histories. Nothing measured here is fed back to the builders."
          passed={survivors}
          entering={alpha}
          steps={gateThree}
        />
      </div>
    </Card>
  );
}

function GateDisclosure({
  number,
  title,
  question,
  explainer,
  passed,
  entering,
  steps,
}: {
  number: number;
  title: string;
  question: string;
  explainer: string;
  passed: number;
  entering: number;
  steps: GateStep[];
}) {
  const rate = entering ? Math.max(0, Math.min(100, (passed / entering) * 100)) : 0;
  const cumulative = steps.filter((step) => step.source === "column");
  const analysis = steps.filter((step) => step.source === "analysis");
  return (
    <details className="group border-b border-line last:border-b-0">
      <summary className="focusable grid cursor-pointer list-none grid-cols-[auto_1fr] items-start gap-x-3 gap-y-2 px-5 py-4 hover:bg-subtle/60 sm:grid-cols-[auto_1fr_16rem] sm:px-6 [&::-webkit-details-marker]:hidden">
        <ChevronRight className="mt-0.5 h-4 w-4 text-ink-mute transition-transform group-open:rotate-90" />
        <div className="min-w-0">
          <div className="text-sm font-semibold text-ink">
            <span className="mr-2 text-xs font-normal text-ink-mute">Gate {number}</span>
            {title}
          </div>
          <p className="mt-0.5 text-[13px] text-ink-soft">{question}</p>
        </div>
        <div className="col-start-2 sm:col-start-3">
          <div className="flex items-baseline justify-between gap-2 text-[13px]">
            <span>
              <span className="font-semibold text-ink">{fmtInt(passed)}</span>
              <span className="text-ink-mute"> of {fmtInt(entering)} passed</span>
            </span>
            <span className="tabular-nums text-ink-mute">{rate.toFixed(1)}%</span>
          </div>
          <div className="mt-1.5 h-1.5 overflow-hidden rounded-sm bg-viz-1/15">
            <div className="h-full rounded-sm bg-viz-1" style={{ width: `${Math.max(rate, passed ? 1 : 0)}%` }} />
          </div>
          <div className="mt-1 text-2xs text-ink-mute">
            {steps.length} {steps.length === 1 ? "check" : "checks"}
          </div>
        </div>
      </summary>
      <div className="space-y-4 px-5 pb-5 sm:px-6 sm:pl-[3.25rem]">
        <p className="max-w-4xl text-[13px] leading-5 text-ink-soft">{explainer}</p>
        {cumulative.length ? (
          <CheckTable
            steps={cumulative}
            countLabel="Still in"
            dropLabel="Stopped here"
            dropFor={(step, index) => {
              const previous = index === 0 ? entering : cumulative[index - 1].passed;
              return Math.max(0, previous - step.passed);
            }}
          />
        ) : (
          <p className="text-[13px] text-ink-mute">No stored checks for this gate yet.</p>
        )}
        {analysis.length > 0 && (
          <div>
            <h4 className="text-[13px] font-semibold text-ink">Robustness analysis, per check</h4>
            <p className="mb-2 mt-0.5 max-w-4xl text-xs leading-5 text-ink-mute">
              A finalist must pass all of these at once. Each count is how many analyzed finalists
              cleared that one check, not a running total, so the check doing the rejecting is visible.
            </p>
            <CheckTable steps={analysis} countLabel="Passed" />
          </div>
        )}
      </div>
    </details>
  );
}

/** Every named check: what it measures, the exact bar, and how many cleared it. */
function CheckTable({
  steps,
  countLabel,
  dropLabel,
  dropFor,
}: {
  steps: GateStep[];
  countLabel: string;
  dropLabel?: string;
  dropFor?: (step: GateStep, index: number) => number;
}) {
  return (
    <div className="overflow-x-auto rounded-md border border-line">
      <table className="data-table min-w-[720px]">
        <thead>
          <tr>
            <th className="w-[45%]">Check</th>
            <th>Passes when</th>
            <th className="num">{countLabel}</th>
            {dropLabel && <th className="num">{dropLabel}</th>}
          </tr>
        </thead>
        <tbody>
          {steps.map((step, index) => {
            const dropped = dropFor?.(step, index) ?? 0;
            return (
              <tr key={step.n}>
                <td>
                  <div className="font-medium text-ink">{step.desc}</div>
                  <div className="mt-0.5 text-xs leading-5 text-ink-mute">{step.what}</div>
                </td>
                <td className="font-mono text-xs leading-5 text-ink-soft">{step.threshold}</td>
                <td className="num font-medium text-ink">{fmtInt(step.passed)}</td>
                {dropLabel && (
                  <td className={dropped ? "num text-bad" : "num text-ink-mute"}>
                    {dropped ? `−${fmtInt(dropped)}` : "0"}
                  </td>
                )}
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
