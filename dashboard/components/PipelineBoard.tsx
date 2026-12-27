"use client";

import { ChevronDown, ExternalLink, Search } from "lucide-react";
import clsx from "clsx";
import { useEffect, useRef, useState } from "react";
import { useRuntime } from "./RuntimeProvider";
import { useData } from "./useData";
import { Card, Chip, MetricLabel, SectionTitle, StrategyProgressBar } from "./ui";
import { fmtInt, fmtNum, fmtSignedPct, timeAgo } from "@/lib/format";
import { viz } from "@/lib/theme";
import type { CachedStrategy, TelemetryRollup, WorkflowLane, WorkflowLiveSnapshot } from "@/lib/types";

const STAGES = ["Research", "Cache", "Builder 1", "Builder 2", "Builder 3", "Builder 4", "Holdout"];

export function PipelineBoard() {
  const runtime = useRuntime();
  const { data: telemetry } = useData<TelemetryRollup>("/api/telemetry", runtime.active);
  const overallAvgMs = telemetry?.avgStrategyMs ?? 0;
  const processes = runtime.processes.filter((process) => process.active);
  const activeWorkflows = runtime.workflows.filter((workflow) => workflow.active);
  const terminating = runtime.termination.state === "requested" || runtime.termination.state === "draining";

  return (
    <Card className="overflow-hidden">
      <div className="p-5 sm:p-6">
        <SectionTitle
          title="Research pipeline"
          description={
            terminating
              ? "A termination was requested: the current cycle finishes and every result is stored before shutdown."
              : runtime.active
                ? `${processes.length} backend ${processes.length === 1 ? "process" : "processes"} running.`
                : "No backend process is running. Start the loop with python start_loop.py; stored results stay available meanwhile."
          }
          right={
            <Chip tone={terminating ? "warn" : runtime.active ? "ok" : "neutral"}>
              {terminating ? "Shutting down" : runtime.active ? "Running" : "Idle"}
            </Chip>
          }
        />

        {processes.length > 0 && (
          <div className="mb-5 overflow-x-auto rounded-md border border-line">
            <table className="data-table min-w-[640px]">
              <thead>
                <tr>
                  <th>Process</th>
                  <th>Command</th>
                  <th>Heartbeat</th>
                  <th>Activity</th>
                </tr>
              </thead>
              <tbody>
                {processes.map((process) => (
                  <tr key={process.id}>
                    <td className="whitespace-nowrap font-mono text-xs text-ink">
                      {process.hostname || "local"} · {process.pid}
                    </td>
                    <td className="font-mono text-xs">bot.py {process.command}</td>
                    <td className="whitespace-nowrap">{timeAgo(process.heartbeatAt)}</td>
                    <td className="text-ink">
                      {process.detail ? <ProcessDetail detail={process.detail} /> : <span className="text-ink-mute">—</span>}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        <div className="grid gap-4 lg:grid-cols-2">
          {(["A", "B"] as const).map((workflowId) => (
            <WorkflowCard
              key={workflowId}
              workflowId={workflowId}
              workflow={activeWorkflows.find((workflow) => workflow.workflowId === workflowId)}
              entries={runtime.cache.entries.filter((entry) => entry.workflowId === workflowId)}
              backendActive={runtime.active}
              estimateMs={
                telemetry?.byWorkflow.find((w) => w.workflowId === workflowId)?.avgStrategyMs ||
                overallAvgMs
              }
              agents={telemetry?.perAgent.filter((agent) => agent.workflowId === workflowId) ?? []}
              snapshot={runtime.liveSnapshots.find((item) => item.workflowId === workflowId)}
            />
          ))}
        </div>
      </div>

      <div className="grid grid-cols-2 gap-px border-t border-line bg-line sm:grid-cols-4">
        <Count label="Article sources scanned" value={runtime.sources.scanned} />
        <Count label="Queued to build" value={runtime.cache.queued} />
        <Count label="Building now" value={runtime.cache.building} />
        <Count label="Built" value={runtime.cache.completed} />
      </div>
    </Card>
  );
}

/** The article-strategy cache, split onto its own page/route. */
export function ArticleCache() {
  const runtime = useRuntime();
  return <CacheBoard entries={runtime.cache.entries} />;
}

/**
 * Render a backend process's detail string. When the backend is idling between
 * cycles it reports "next cycle in M minutes"; we anchor that to the moment the
 * value arrived in the browser and tick it down once a second so the dashboard
 * shows a live countdown instead of a frozen number. Any other detail (active
 * research stages, etc.) is shown verbatim.
 */
function ProcessDetail({ detail }: { detail: string }) {
  const match = /next cycle in\s+([\d.]+)\s*minutes?/i.exec(detail);
  const minutes = match ? Number.parseFloat(match[1]) : Number.NaN;
  const targetRef = useRef<number | null>(null);
  const [remainingMs, setRemainingMs] = useState<number | null>(null);

  useEffect(() => {
    if (!Number.isFinite(minutes)) {
      targetRef.current = null;
      setRemainingMs(null);
      return;
    }
    // Re-anchor to the client clock each time a fresh value arrives, so there is
    // no server/client skew and the count stays accurate between revalidations.
    targetRef.current = Date.now() + minutes * 60_000;
    const tick = () =>
      setRemainingMs(targetRef.current == null ? null : Math.max(0, targetRef.current - Date.now()));
    tick();
    const id = setInterval(tick, 1_000);
    return () => clearInterval(id);
  }, [minutes, detail]);

  if (!Number.isFinite(minutes) || remainingMs == null) return <>{detail}</>;

  const totalSeconds = Math.round(remainingMs / 1_000);
  const mm = Math.floor(totalSeconds / 60);
  const ss = String(totalSeconds % 60).padStart(2, "0");
  return (
    <span className="tabular-nums">
      next cycle in {mm}:{ss}
    </span>
  );
}

function WorkflowCard({
  workflowId,
  workflow,
  entries,
  backendActive,
  estimateMs,
  agents,
  snapshot,
}: {
  workflowId: "A" | "B";
  workflow?: WorkflowLane;
  entries: CachedStrategy[];
  backendActive: boolean;
  /** This lane's mean build time (overall mean as fallback) — the bar's full-scale. */
  estimateMs: number;
  agents: TelemetryRollup["perAgent"];
  snapshot?: WorkflowLiveSnapshot;
}) {
  const [expanded, setExpanded] = useState(false);
  const [evidenceTab, setEvidenceTab] = useState<EvidenceTab>("overview");
  const { data: snapshotDetail } = useData<WorkflowLiveSnapshot>(
    expanded ? `/api/workflows/${workflowId}/live` : null,
    expanded && backendActive,
  );
  const liveSnapshot = snapshotDetail ?? snapshot;
  const activeIndex = workflow ? stageIndex(workflow.stage, workflow.builderNumber) : -1;
  const building = entries.find((entry) => entry.status === "building");
  const current = building ?? entries.find((entry) => entry.status === "queued");
  const queued = entries.filter((entry) => entry.status === "queued").length;
  // Batches can be short when article supply is thin, so the count comes from
  // the batch itself rather than an assumed four.
  const batchSize = current ? entries.filter((entry) => entry.batchId === current.batchId).length : 0;
  const iter = workflow ? parseIterations(workflow.detail, workflow.builderNumber) : null;
  const maxAgentTokens = Math.max(1, ...agents.map((agent) => agent.totalTokens));
  // A "building" row with no backend running was interrupted mid-build; timing
  // it against the average would only count the hours since the process died.
  const interrupted = Boolean(building) && !backendActive;
  return (
    <div className={clsx("min-w-0 rounded-md border border-line p-4", expanded && "lg:col-span-2")}>
      <div className="flex items-start justify-between gap-3">
        <div className="min-w-0">
          <h3 className="text-sm font-semibold text-ink">Workflow {workflowId}</h3>
          <p className="mt-0.5 text-xs text-ink-mute">Own article batch · up to 3 cycles · 12 builder iterations</p>
        </div>
        <Chip tone={workflow ? "info" : backendActive ? "warn" : "neutral"}>
          {workflow ? stageLabel(workflow.stage, workflow.builderNumber) : backendActive ? "Waiting" : "Offline"}
        </Chip>
      </div>

      <ol className="mt-4 grid grid-cols-7 gap-1" aria-label={`Workflow ${workflowId} stage`}>
        {STAGES.map((stage, index) => {
          const done = activeIndex >= 0 && index < activeIndex;
          const now = index === activeIndex;
          return (
            <li key={stage} className="min-w-0" aria-current={now ? "step" : undefined}>
              <div className={clsx("h-1 rounded-sm", now ? "bg-accent" : done ? "bg-ink-mute/60" : "bg-line")} />
              <div className={clsx("mt-1.5 truncate text-2xs", now ? "font-medium text-ink" : "text-ink-mute")}>
                {stage.replace("Builder ", "B")}
              </div>
            </li>
          );
        })}
      </ol>

      {iter && (
        <p className="mt-3 text-xs text-ink-soft">
          Cycle {iter.cycle} of 3 · Builder {iter.builder} of 4 ·{" "}
          <span className="font-medium text-ink">iteration {iter.iteration} of 12</span>
        </p>
      )}

      <div className="mt-4 border-t border-line pt-3">
        {current && (
          <div className="mb-2 flex items-start justify-between gap-3">
            <div className="min-w-0">
              <div className="text-xs text-ink-mute">
                {interrupted ? "Interrupted while building" : building ? "Building" : "Next up"} · article {current.position} of {batchSize}
              </div>
              <div className="truncate text-sm font-medium text-ink">{current.strategyName}</div>
              {/^https?:\/\//i.test(current.articleUrl) ? (
                <a
                  href={current.articleUrl}
                  target="_blank"
                  rel="noreferrer"
                  className="mt-0.5 inline-flex max-w-full items-center gap-1 text-xs text-accent hover:underline"
                >
                  <span className="truncate">{current.articleTitle}</span>
                  <ExternalLink className="h-3 w-3 shrink-0" />
                </a>
              ) : (
                <div className="mt-0.5 truncate text-xs text-ink-soft">{current.articleTitle}</div>
              )}
            </div>
            <span className="shrink-0 text-xs text-ink-mute">{queued} queued</span>
          </div>
        )}
        <p className="text-[13px] leading-5 text-ink-soft">
          {workflow?.detail || (backendActive ? "Waiting for its next cached article." : "No backend process is running.")}
        </p>
        {building?.startedAt && estimateMs > 0 && !interrupted && (
          <div className="mt-3">
            <StrategyProgressBar
              startedAt={building.startedAt}
              estimateMs={estimateMs}
              label="Testing this strategy"
              caption={`vs. Workflow ${workflowId}'s average build time`}
            />
          </div>
        )}
        {workflow && (
          <div className="mt-2 text-xs text-ink-mute">Updated {timeAgo(workflow.updatedAt)}</div>
        )}
      </div>

      <button
        type="button"
        onClick={() => setExpanded((value) => !value)}
        className="focusable mt-3 flex w-full items-center justify-between rounded-md border border-line px-3 py-2 text-left text-[13px] font-medium text-ink transition-colors hover:bg-subtle"
        aria-expanded={expanded}
      >
        {expanded ? "Hide build evidence" : "Show build evidence"}
        <ChevronDown className={clsx("h-4 w-4 text-ink-mute transition-transform", expanded && "rotate-180")} />
      </button>

      {expanded && (
        <div className="mt-3 space-y-4">
          <dl className="grid gap-px overflow-hidden rounded-md border border-line bg-line sm:grid-cols-2">
            <EvidenceFact label="Current stage" value={workflow ? stageLabel(workflow.stage, workflow.builderNumber) : backendActive ? "Waiting" : "Offline"} />
            <EvidenceFact label="Last runtime update" value={workflow ? timeAgo(workflow.updatedAt) : "No live heartbeat"} />
          </dl>

          {liveSnapshot ? (
            <LiveEvidence snapshot={liveSnapshot} tab={evidenceTab} onTab={setEvidenceTab} />
          ) : (
            <EvidenceUnavailable text="No builder snapshot has been recorded yet. The first code, metric and out-of-sample chart snapshot appears after Builder 1 finishes its sandbox test." />
          )}

          <div>
            <h4 className="mb-2 text-[13px] font-semibold text-ink">Agent calls recorded for this workflow</h4>
            {agents.length ? (
              <div className="overflow-x-auto rounded-md border border-line">
                <table className="data-table min-w-[560px]">
                  <thead>
                    <tr>
                      <th>Agent</th>
                      <th className="num">Calls</th>
                      <th>Tokens</th>
                      <th>Last status</th>
                      <th className="num">Last response</th>
                      <th>Last call</th>
                    </tr>
                  </thead>
                  <tbody>
                    {agents.map((agent) => {
                      const activeAgent = workflow?.builderNumber
                        ? agent.role === `builder_${workflow.builderNumber}`
                        : workflow?.stage.includes("research") && agent.role === "research";
                      return (
                        <tr key={agent.role} className={clsx(activeAgent && "bg-accent-soft/60")}>
                          <td className="whitespace-nowrap capitalize text-ink">
                            {agent.role.replace("_", " ")}
                            {activeAgent && <span className="ml-1.5 text-xs normal-case text-accent">active</span>}
                          </td>
                          <td className="num">{agent.calls.toLocaleString()}</td>
                          <td>
                            <div className="flex items-center gap-2">
                              <div className="h-1.5 w-20 overflow-hidden rounded-sm bg-viz-1/15">
                                <div
                                  className="h-full rounded-sm bg-viz-1"
                                  style={{ width: `${Math.max(agent.calls ? 4 : 0, (agent.totalTokens / maxAgentTokens) * 100)}%` }}
                                />
                              </div>
                              <span className="tabular-nums">{compactNumber(agent.totalTokens)}</span>
                            </div>
                          </td>
                          <td>{agent.lastStatus || "never"}</td>
                          <td className="num">{agent.lastResponseMs == null ? "—" : formatDuration(agent.lastResponseMs)}</td>
                          <td className="whitespace-nowrap">{agent.lastCalledAt ? timeAgo(agent.lastCalledAt) : "never"}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            ) : (
              <p className="text-[13px] text-ink-mute">No agent calls have been recorded for this workflow.</p>
            )}
          </div>
        </div>
      )}
    </div>
  );
}

type EvidenceTab = "overview" | "code" | "iterations" | "robustness";

function LiveEvidence({
  snapshot,
  tab,
  onTab,
}: {
  snapshot: WorkflowLiveSnapshot;
  tab: EvidenceTab;
  onTab: (tab: EvidenceTab) => void;
}) {
  const tabs: { id: EvidenceTab; label: string }[] = [
    { id: "overview", label: "Backtest" },
    { id: "code", label: "Code" },
    { id: "iterations", label: "Iterations" },
    { id: "robustness", label: "Robustness" },
  ];
  return (
    <div className="overflow-hidden rounded-md border border-line">
      <div className="flex overflow-x-auto border-b border-line px-2" role="tablist" aria-label="Live workflow evidence">
        {tabs.map(({ id, label }) => (
          <button
            key={id}
            type="button"
            role="tab"
            aria-selected={tab === id}
            onClick={() => onTab(id)}
            className={clsx(
              "focusable -mb-px whitespace-nowrap border-b-2 px-3 py-2.5 text-[13px] font-medium",
              tab === id ? "border-accent text-ink" : "border-transparent text-ink-mute hover:text-ink",
            )}
          >
            {label}
          </button>
        ))}
      </div>
      <div className="p-4">
        <div className="mb-3 flex flex-wrap items-center gap-x-2 gap-y-1 text-xs text-ink-mute">
          <Chip tone={snapshot.status === "completed" ? "ok" : "info"}>{snapshot.stage.replaceAll("_", " ")}</Chip>
          <span>Iteration {snapshot.iteration} of 12</span>
          <span aria-hidden>·</span>
          <span>Snapshot {timeAgo(snapshot.updatedAt)}</span>
          {snapshot.codeHash ? <><span aria-hidden>·</span><span className="font-mono">code {snapshot.codeHash}</span></> : null}
        </div>

        {tab === "overview" && <BacktestEvidence snapshot={snapshot} />}
        {tab === "code" && <CodeEvidence snapshot={snapshot} />}
        {tab === "iterations" && <IterationEvidence snapshot={snapshot} />}
        {tab === "robustness" && <RobustnessEvidence snapshot={snapshot} />}
      </div>
    </div>
  );
}

function BacktestEvidence({ snapshot }: { snapshot: WorkflowLiveSnapshot }) {
  const is = snapshot.metrics?.is ?? {};
  const oos = snapshot.metrics?.oos ?? {};
  const points = snapshot.equity?.points ?? [];
  return (
    <div className="space-y-3">
      {snapshot.hypothesis && (
        <p className="text-[13px] leading-5 text-ink-soft">
          <span className="font-medium text-ink">Builder hypothesis:</span> {snapshot.hypothesis}
        </p>
      )}
      <div className="grid grid-cols-2 gap-px overflow-hidden rounded-md border border-line bg-line sm:grid-cols-4">
        <LiveMetric label="OOS return" value={fmtSignedPct(oos.return_pct)} signed={oos.return_pct} />
        <LiveMetric label="OOS Sharpe" value={fmtNum(oos.sharpe)} />
        <LiveMetric label="Max drawdown" value={fmtSignedPct(oos.max_drawdown_pct)} />
        <LiveMetric label="OOS trades" value={fmtInt(oos.num_trades)} />
        <LiveMetric label="IS return" value={fmtSignedPct(is.return_pct)} muted />
        <LiveMetric label="IS Sharpe" value={fmtNum(is.sharpe)} muted />
        <LiveMetric label="Win rate" value={oos.win_rate_pct == null ? "—" : `${fmtNum(oos.win_rate_pct)}%`} muted />
        <LiveMetric label="Buy-and-hold return" value={fmtSignedPct(oos.market_return_pct)} muted />
      </div>
      {points.length > 1 ? (
        <EquityPreview
          points={points}
          label={snapshot.equity.label || "Measured OOS cumulative return"}
          symbol={snapshot.equity.symbol || ""}
        />
      ) : (
        <EvidenceUnavailable text="The latest sandbox result did not return enough equity points for a chart." />
      )}
      <div className="grid grid-cols-2 gap-px overflow-hidden rounded-md border border-line bg-line">
        <LiveMetric
          label={`Bull-regime exits · ${fmtInt(oos.bull_trades)} trades`}
          value={oos.bull_trades ? fmtSignedPct(oos.bull_return_pct) : "—"}
          signed={oos.bull_trades ? oos.bull_return_pct : undefined}
        />
        <LiveMetric
          label={`Bear-regime exits · ${fmtInt(oos.bear_trades)} trades`}
          value={oos.bear_trades ? fmtSignedPct(oos.bear_return_pct) : "—"}
          signed={oos.bear_trades ? oos.bear_return_pct : undefined}
        />
      </div>
    </div>
  );
}

function CodeEvidence({ snapshot }: { snapshot: WorkflowLiveSnapshot }) {
  if (!snapshot.codeVisible) {
    return <EvidenceUnavailable text="Generated source is hidden. Set DASHBOARD_EXPOSE_GENERATED_CODE=1 to show the bounded code snapshot." />;
  }
  if (!snapshot.latestCode) {
    return <EvidenceUnavailable text="No runnable generated source has been recorded for this workflow yet." />;
  }
  return (
    <div>
      <div className="mb-2 flex flex-wrap items-center justify-between gap-2 text-xs text-ink-mute">
        <span>Current incumbent code · {snapshot.codeChars.toLocaleString()} characters</span>
        <Chip tone={snapshot.latestAccepted === false ? "warn" : "ok"}>
          {snapshot.latestAccepted === false ? "Latest edit rejected; incumbent shown" : "Accepted incumbent"}
        </Chip>
      </div>
      <pre className="max-h-[28rem] overflow-auto rounded-md border border-line bg-subtle p-3 font-mono text-xs leading-5 text-ink"><code>{snapshot.latestCode}</code></pre>
      {snapshot.latestCodeTruncated && <p className="mt-2 text-xs text-warn">Preview capped at 60,000 characters; the code hash refers to the complete source.</p>}
    </div>
  );
}

function IterationEvidence({ snapshot }: { snapshot: WorkflowLiveSnapshot }) {
  if (!snapshot.history?.length) return <EvidenceUnavailable text="No builder iteration has finished yet." />;
  return (
    <ol className="divide-y divide-line rounded-md border border-line">
      {snapshot.history.map((row, index) => (
        <li key={`${row.iteration}-${index}`} className="px-3 py-2.5">
          <div className="flex items-center justify-between gap-2">
            <div className="text-[13px] font-medium capitalize text-ink">
              <span className="mr-1.5 font-mono text-xs font-normal text-ink-mute">#{(row.iteration ?? index) + 1}</span>
              {(row.builder_role || "builder").replace("_", " ")}
            </div>
            <Chip tone={row.error ? "bad" : row.accepted ? "ok" : "neutral"}>
              {row.error ? "Error" : row.accepted ? "Accepted" : row.termination_reason ? "Gated" : "Below incumbent"}
            </Chip>
          </div>
          {row.hypothesis && <p className="mt-1 text-xs leading-5 text-ink-soft">{row.hypothesis}</p>}
          <div className="mt-1.5 flex flex-wrap gap-x-3 gap-y-1 text-xs tabular-nums text-ink-mute">
            <span>OOS {fmtSignedPct(row.oos_return_pct)}</span>
            <span>Sharpe {fmtNum(row.oos_sharpe)}</span>
            <span>Max DD {fmtSignedPct(row.oos_max_drawdown_pct)}</span>
            <span>{fmtInt(row.oos_trades)} trades</span>
            {row.test_reused ? <span>cached test reused</span> : null}
          </div>
          {(row.termination_reason || row.error) && (
            <p className="mt-1.5 text-xs leading-5 text-bad">{row.termination_reason || row.error}</p>
          )}
        </li>
      ))}
    </ol>
  );
}

function RobustnessEvidence({ snapshot }: { snapshot: WorkflowLiveSnapshot }) {
  const mc = snapshot.monteCarlo ?? {};
  const hasMonteCarlo = mc.probabilityLoss != null;
  const checks = snapshot.robustness?.checks ?? [];
  return (
    <div className="space-y-3">
      {hasMonteCarlo ? (
        <>
          <div className="grid grid-cols-3 gap-px overflow-hidden rounded-md border border-line bg-line">
            <LiveMetric label="Chance of loss" value={fmtProbability(mc.probabilityLoss)} />
            <LiveMetric label="Drawdown worse than 25%" value={fmtProbability(mc.probabilityDrawdown25)} />
            <LiveMetric label="Ruin (−50%)" value={fmtProbability(mc.probabilityRuin50)} />
          </div>
          {(mc.returnHistogram?.length ?? 0) > 0 && <Histogram rows={mc.returnHistogram ?? []} label="Monte Carlo terminal-return distribution" />}
        </>
      ) : (
        <EvidenceUnavailable text="Monte Carlo runs only for finalists, after every builder and walk-forward gate passes. Nothing is shown before that computation actually happens." />
      )}
      {checks.length > 0 && (
        <ul className="divide-y divide-line rounded-md border border-line">
          {checks.map((check, index) => (
            <li key={`${check.name}-${index}`} className="flex items-start gap-2 px-3 py-2 text-[13px]">
              <span className={clsx("mt-0.5 shrink-0 text-xs font-medium", check.passed ? "text-ok" : "text-bad")}>
                {check.passed ? "Pass" : "Fail"}
              </span>
              <div className="min-w-0">
                <div className="text-ink">{check.name || `Check ${index + 1}`}</div>
                {check.detail && <div className="mt-0.5 text-xs text-ink-mute">{check.detail}</div>}
              </div>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

function LiveMetric({
  label,
  value,
  muted = false,
  signed,
}: {
  label: string;
  value: string;
  muted?: boolean;
  /** When given, the value is colored by its sign (gain vs loss). */
  signed?: number | null;
}) {
  const tone = signed == null || !Number.isFinite(signed)
    ? muted ? "text-ink-soft" : "text-ink"
    : signed < 0 ? "text-bad" : "text-ok";
  return (
    <div className="bg-surface px-3 py-2">
      <MetricLabel label={label} className="text-xs text-ink-mute" />
      <div className={clsx("mt-0.5 text-sm font-semibold tabular-nums", tone)}>{value}</div>
    </div>
  );
}

function EquityPreview({ points, label, symbol }: { points: { ts: string; returnPct: number }[]; label: string; symbol: string }) {
  const values = points.map((point) => point.returnPct);
  const low = Math.min(0, ...values), high = Math.max(0, ...values);
  const span = Math.max(1, high - low);
  const coords = points.map((point, index) => `${(index / Math.max(1, points.length - 1)) * 100},${92 - ((point.returnPct - low) / span) * 84}`).join(" ");
  const zeroY = 92 - ((0 - low) / span) * 84;
  const last = values.at(-1) ?? 0;
  return (
    <div className="rounded-md border border-line p-3">
      <div className="flex items-start justify-between gap-3">
        <div>
          <div className="text-[13px] font-medium text-ink">{label}</div>
          <div className="text-xs text-ink-mute">{symbol ? `${symbol} · ` : ""}sandbox equity, as percent gain from the window start</div>
        </div>
        <div className={clsx("text-sm font-semibold tabular-nums", last < 0 ? "text-bad" : "text-ok")}>{fmtSignedPct(last)}</div>
      </div>
      <svg viewBox="0 0 100 100" className="mt-2 h-32 w-full" preserveAspectRatio="none" role="img" aria-label={`${label}: ${fmtSignedPct(last)}`}>
        <line x1="0" x2="100" y1={zeroY} y2={zeroY} stroke={viz.baseline} strokeWidth="1" vectorEffect="non-scaling-stroke" />
        <polyline points={coords} fill="none" stroke={viz.series1} strokeWidth="2" strokeLinejoin="round" strokeLinecap="round" vectorEffect="non-scaling-stroke" />
      </svg>
      <div className="flex justify-between text-xs tabular-nums text-ink-mute"><span>Low {fmtSignedPct(low)}</span><span>High {fmtSignedPct(high)}</span></div>
    </div>
  );
}

function Histogram({ rows, label }: { rows: { left: number; right: number; count: number }[]; label: string }) {
  const max = Math.max(1, ...rows.map((row) => row.count));
  return (
    <div className="rounded-md border border-line p-3">
      <div className="mb-0.5 text-[13px] font-medium text-ink">{label}</div>
      <div className="mb-2 text-xs text-ink-mute">Blue buckets ended in profit, red in loss.</div>
      <div className="flex h-24 items-end gap-0.5" role="img" aria-label={label}>
        {rows.map((row, index) => (
          <div
            key={index}
            title={`${fmtNum(row.left, 1)}% to ${fmtNum(row.right, 1)}%: ${row.count} paths`}
            className={clsx("min-w-0 flex-1 rounded-t-sm", row.right <= 0 ? "bg-viz-loss" : "bg-viz-gain")}
            style={{ height: `${Math.max(2, (row.count / max) * 100)}%` }}
          />
        ))}
      </div>
      <div className="mt-1 flex justify-between text-xs tabular-nums text-ink-mute"><span>{fmtSignedPct(rows[0]?.left)}</span><span>{fmtSignedPct(rows.at(-1)?.right)}</span></div>
    </div>
  );
}

function EvidenceUnavailable({ text }: { text: string }) {
  return <div className="rounded-md border border-dashed border-line-strong px-3 py-3 text-[13px] leading-5 text-ink-soft">{text}</div>;
}

function fmtProbability(value: number | null | undefined): string {
  return value == null || !Number.isFinite(value) ? "—" : `${(value * 100).toFixed(1)}%`;
}

/** Batch statuses the runtime treats as "live" — a lane actively working on it,
 * as opposed to `complete` (finished, kept only to avoid an empty lane) or
 * `error` (never shown; see cacheCounts in lib/db.ts). */
const LIVE_BATCH_STATUSES = new Set(["active", "filling", "ready"]);

/** "building" -> "Building", "failed" -> "Failed" — capitalizes raw DB status
 * words for display without hardcoding a per-status label map. */
function capitalizeWord(value: string): string {
  return value ? value.charAt(0).toUpperCase() + value.slice(1) : value;
}

function CacheBoard({ entries }: { entries: CachedStrategy[] }) {
  const [query, setQuery] = useState("");
  const q = query.trim().toLowerCase();
  const visibleEntries = entries.filter((entry) => !q || [
    entry.strategyName,
    entry.assetClass,
    entry.articleTitle,
    entry.articleUrl,
    entry.workflowId,
    entry.status,
  ].join(" ").toLowerCase().includes(q));
  return (
    <Card className="p-5 sm:p-6">
      <SectionTitle
        title="Cached articles by workflow"
        description="Each workflow builds only its own batch. A row is one article and the one strategy written from it."
        right={
          <div className="relative w-full sm:w-72">
            <Search className="pointer-events-none absolute left-2.5 top-1/2 h-4 w-4 -translate-y-1/2 text-ink-mute" />
            <input
              value={query}
              onChange={(event) => setQuery(event.target.value)}
              placeholder="Search article or strategy"
              aria-label="Search cached articles"
              className="input pl-8"
            />
          </div>
        }
      />
      {visibleEntries.length ? (
        <div className="grid gap-5 lg:grid-cols-2">
          {(["A", "B"] as const).map((workflowId) => {
            const laneEntries = visibleEntries.filter((entry) => entry.workflowId === workflowId);
            // State the truth about what's actually rendered below: which
            // batch status(es) contributed these rows (e.g. a live "filling"
            // batch, a handover's "filling + complete" mix, or just a
            // fallback "complete" batch) and how many articles that is —
            // never a hardcoded "4 unique articles / batch" caption.
            const laneStatuses = Array.from(new Set(laneEntries.map((entry) => entry.batchStatus)));
            const laneLabel = laneStatuses.length
              ? laneStatuses.map(capitalizeWord).join(" + ")
              : "No batch";
            return (
              <div key={workflowId} className="min-w-0">
                <div className="mb-2 flex items-baseline justify-between gap-2">
                  <h3 className="text-[13px] font-semibold text-ink">Workflow {workflowId}</h3>
                  <span className="text-xs text-ink-mute">
                    {laneLabel} batch · {laneEntries.length} article{laneEntries.length === 1 ? "" : "s"}
                  </span>
                </div>
                {laneEntries.length ? (
                  <ul className="divide-y divide-line rounded-md border border-line">
                    {laneEntries.map((entry) => (
                      <ArticleRow key={`${entry.batchId}-${entry.position}`} entry={entry} />
                    ))}
                  </ul>
                ) : (
                  <p className="rounded-md border border-dashed border-line-strong px-3 py-3 text-[13px] text-ink-mute">Nothing in this lane matches.</p>
                )}
              </div>
            );
          })}
        </div>
      ) : (
        <div className="rounded-md border border-dashed border-line-strong px-4 py-8 text-center text-[13px] text-ink-soft">
          {entries.length
            ? "Nothing matches this search."
            : "No live or recently finished batch. Each workflow shows its articles here once research fills a batch."}
        </div>
      )}
    </Card>
  );
}

function ArticleRow({ entry }: { entry: CachedStrategy }) {
  const validUrl = /^https?:\/\//i.test(entry.articleUrl);
  const isLiveBatch = LIVE_BATCH_STATUSES.has(entry.batchStatus);
  return (
    <li className="flex items-start gap-3 px-3 py-2.5">
      <span className="w-4 shrink-0 pt-px font-mono text-xs text-ink-mute">{entry.position}</span>
      <div className="min-w-0 flex-1">
        <div className="truncate text-[13px] font-medium text-ink">{entry.strategyName}</div>
        <div className="mt-0.5 flex min-w-0 items-center gap-1.5 text-xs text-ink-mute">
          <span className="shrink-0">{entry.assetClass}</span>
          <span aria-hidden>·</span>
          {validUrl ? (
            <a href={entry.articleUrl} target="_blank" rel="noreferrer" className="inline-flex min-w-0 items-center gap-1 text-accent hover:underline">
              <span className="truncate">{entry.articleTitle}</span><ExternalLink className="h-3 w-3 shrink-0" />
            </a>
          ) : <span className="truncate">{entry.articleTitle}</span>}
        </div>
      </div>
      <Chip tone={entry.status === "built" ? "ok" : entry.status === "building" ? "warn" : isLiveBatch ? "info" : "neutral"}>
        {capitalizeWord(entry.status)}
      </Chip>
    </li>
  );
}

/**
 * Pull the live "where in the Builder 1-4 × 3-cycle loop are we" position out of a
 * workflow lane. The backend's detail strings read like "Cycle 2/3 · Builder 3 ·
 * Tuner: ..."; `builderNumber` is also tracked as a column. We map that to a flat
 * iteration index out of 12 (4 builders × 3 cycles) so the UI can show iteration
 * progress. Returns null when no builder cycle is in flight (research, cache load,
 * holdout, idle), so the badge only appears during active building.
 */
function parseIterations(detail: string, builderNumber: number): {
  cycle: number;
  builder: number;
  iteration: number;
} | null {
  const cycleMatch = /cycle\s+(\d+)\s*\/\s*3/i.exec(detail || "");
  const builderMatch = /builder[_ ]?([1-4])/i.exec(detail || "");
  const builder = builderNumber >= 1 && builderNumber <= 4
    ? builderNumber
    : builderMatch ? Number(builderMatch[1]) : 0;
  if (!cycleMatch && !builder) return null;
  const cycle = cycleMatch ? Math.max(1, Math.min(3, Number(cycleMatch[1]))) : 1;
  const safeBuilder = builder >= 1 && builder <= 4 ? builder : 1;
  const iteration = (cycle - 1) * 4 + safeBuilder;
  return { cycle, builder: safeBuilder, iteration };
}

function stageIndex(stage: string, builderNumber: number) {
  if (builderNumber >= 1 && builderNumber <= 4) return builderNumber + 1;
  if (stage === "research" || stage === "cache_research") return 0;
  if (stage === "cache_load" || stage === "market_data") return 1;
  if (stage === "holdout") return 6;
  return stage === "backtest" ? 2 : -1;
}

function stageLabel(stage: string, builderNumber: number) {
  if (builderNumber >= 1 && builderNumber <= 4) {
    return `Builder ${builderNumber}`;
  }
  return ({
    research: "Research Agent",
    cache_research: "Research Agent",
    cache_load: "Cache load",
    market_data: "Market history",
    backtest: "Local testing",
    holdout: "Final holdout",
  } as Record<string, string>)[stage] ?? stage;
}

function Count({ label, value }: { label: string; value: number }) {
  return (
    <div className="bg-surface px-4 py-3">
      <div className="text-xs text-ink-mute">{label}</div>
      <div className="mt-0.5 text-lg font-semibold leading-7 text-ink">{fmtInt(value)}</div>
    </div>
  );
}

function EvidenceFact({ label, value }: { label: string; value: string }) {
  return (
    <div className="bg-surface px-3 py-2">
      <dt className="text-xs text-ink-mute">{label}</dt>
      <dd className="mt-0.5 text-[13px] font-medium text-ink">{value}</dd>
    </div>
  );
}

function compactNumber(value: number): string {
  return Intl.NumberFormat("en", { notation: "compact", maximumFractionDigits: 1 }).format(value);
}

function formatDuration(milliseconds: number): string {
  if (milliseconds < 1_000) return `${Math.round(milliseconds)} ms`;
  return `${(milliseconds / 1_000).toFixed(1)} s`;
}
