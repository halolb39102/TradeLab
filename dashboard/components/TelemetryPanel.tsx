"use client";

import clsx from "clsx";
import { useData } from "./useData";
import { useRuntime } from "./RuntimeProvider";
import { Card, Gauge, SectionTitle, StrategyProgressBar } from "./ui";
import { fmtDuration, fmtInt, fmtTokens, timeAgo } from "@/lib/format";
import type { TelemetryRollup } from "@/lib/types";

type AgentModel = TelemetryRollup["perAgent"][number]["models"][number];

// Used only for the progress bar before any build has been timed.
const FALLBACK_BUILD_MS = 20 * 60_000;

const WORKFLOW_TPM_CAP = 1_250_000;
const TOTAL_TPM_CAP = 2_500_000;
const TOTAL_RPM_CAP = 150;

const ROLE_LABELS: Record<string, string> = {
  research: "Research Agent",
  builder_1: "Builder 1 · architect",
  builder_2: "Builder 2 · debugger",
  builder_3: "Builder 3 · tuner",
  builder_4: "Builder 4 · optimizer",
};

const AGENT_JOBS: Record<string, string> = {
  research: "summarizes fetched articles into specs",
  builder_1: "drafts the strategy code",
  builder_2: "repairs failures",
  builder_3: "local sweep plus a Gemini edit",
  builder_4: "optimizes the incumbent",
};

// Grid order: same agent role on one row, Workflow A in the left column and B in
// the right (the 2-col grid fills left-to-right, so A must immediately precede B
// for each role).
const ROLE_ORDER = ["research", "builder_1", "builder_2", "builder_3", "builder_4"];

export function TelemetryPanel() {
  const runtime = useRuntime();
  const { data } = useData<TelemetryRollup>("/api/telemetry", runtime.active);
  const agents = [...(data?.perAgent ?? [])].sort((a, b) => {
    const roleDelta = ROLE_ORDER.indexOf(a.role) - ROLE_ORDER.indexOf(b.role);
    return roleDelta !== 0 ? roleDelta : a.workflowId.localeCompare(b.workflowId);
  });

  return (
    <div className="space-y-6">
      <Card className="p-5 sm:p-6">
        <SectionTitle
          title="Gemini throughput"
          description="Rolling 60-second totals across all ten agents. Per-model caps are listed per agent below."
        />
        <div className="grid gap-5 lg:grid-cols-2">
          <Gauge label="Tokens per minute" value={data?.rollingTpm ?? 0} max={TOTAL_TPM_CAP} />
          <Gauge label="Requests per minute" value={data?.rollingRpm ?? 0} max={TOTAL_RPM_CAP} />
        </div>
        <p className="mt-4 text-xs text-ink-mute">
          {fmtTokens(data?.totalTokens ?? 0)} tokens spent in total · {fmtInt(data?.dailyRpd ?? 0)} requests since midnight Pacific
        </p>
      </Card>

      <DiscoveryCard discovery={data?.discovery} />

      <StrategyTimingCard
        avgStrategyMs={data?.avgStrategyMs ?? 0}
        strategiesProcessed={data?.strategiesProcessed ?? 0}
        byWorkflow={data?.byWorkflow ?? []}
      />

      <Card className="p-5 sm:p-6">
        <SectionTitle title="Token spend by workflow" description="Each workflow runs five agents on its own five keys." />
        <div className="grid gap-4 lg:grid-cols-2">
          {(["A", "B"] as const).map((workflowId) => {
            const workflow = data?.byWorkflow.find((item) => item.workflowId === workflowId);
            return (
              <div key={workflowId} className="rounded-md border border-line p-4">
                <div className="mb-3 flex items-baseline justify-between gap-3">
                  <h3 className="text-sm font-semibold text-ink">Workflow {workflowId}</h3>
                  <span className="text-xs text-ink-mute">
                    <span className="font-medium text-ink">{fmtTokens(workflow?.tokens ?? 0)}</span> tokens · {fmtInt(workflow?.calls ?? 0)} calls
                  </span>
                </div>
                <Gauge label="Tokens per minute" value={workflow?.tpm ?? 0} max={WORKFLOW_TPM_CAP} />
              </div>
            );
          })}
        </div>
      </Card>

      <Card className="p-5 sm:p-6">
        <SectionTitle
          title="Usage per agent and model"
          description="Each agent walks the same seven-model Gemini fallback chain on its own key; rows are in fallback order and the model last used is marked."
        />
        <div className="grid gap-4 xl:grid-cols-2">
          {agents.map((agent) => (
            <AgentCard key={`${agent.workflowId}:${agent.role}`} agent={agent} />
          ))}
        </div>
        <p className="mt-4 max-w-4xl text-xs leading-5 text-ink-mute">
          Free-tier caps are metered per key and model and reset at midnight Pacific: Flash models allow 5 requests a
          minute and 20 a day, Flash-Lite models 15 a minute and 500 a day, and every model 250k tokens a minute. The
          chain is gemini-3.8-flash → 3.7-flash → 3.6-flash → 3.5-flash → 3.5-flash-lite → 3-flash-preview →
          3.1-flash-lite. The Research Agent only summarizes articles that Tavily found; Builder 3&apos;s local sweep
          uses no quota.
        </p>
      </Card>
    </div>
  );
}

function AgentCard({ agent }: { agent: TelemetryRollup["perAgent"][number] }) {
  const models: AgentModel[] = [...(agent.models ?? [])].sort((a, b) => a.rung - b.rung);
  return (
    <div className="min-w-0 rounded-md border border-line">
      <div className="flex items-start justify-between gap-3 px-4 pt-3.5">
        <div className="min-w-0">
          <h3 className="text-sm font-semibold text-ink">
            {ROLE_LABELS[agent.role] ?? agent.role}
            <span className="ml-1.5 font-normal text-ink-mute">· Workflow {agent.workflowId}</span>
          </h3>
          <p className="mt-0.5 text-xs text-ink-mute">{AGENT_JOBS[agent.role] ?? "Gemini agent"}</p>
        </div>
        <div className="shrink-0 text-right text-xs text-ink-mute">
          <div><span className="font-medium text-ink">{fmtTokens(agent.totalTokens)}</span> tokens</div>
          <div>{fmtInt(agent.calls)} calls</div>
        </div>
      </div>
      <dl className="mt-3 grid grid-cols-3 gap-3 px-4 text-xs">
        <Timing label="Average response" value={formatDuration(agent.avgResponseMs)} />
        <Timing label="Last response" value={agent.lastResponseMs == null ? "—" : formatDuration(agent.lastResponseMs)} />
        <Timing label="Last call" value={agent.lastCalledAt ? timeAgo(agent.lastCalledAt) : "never"} />
      </dl>
      {agent.role === "builder_3" && (
        <p className="mt-3 px-4 text-xs text-ink-soft">
          <span className="font-medium text-ink">{fmtInt(agent.localSweeps)}</span> free local sweeps today
          <span className="text-ink-mute"> (deterministic in-sample sandbox runs, no API quota)</span>
        </p>
      )}
      {models.length === 0 ? (
        <p className="mx-4 my-4 rounded-md border border-dashed border-line-strong px-3 py-4 text-center text-xs text-ink-mute">
          No Gemini calls since midnight Pacific.
        </p>
      ) : (
        <div className="mt-3 overflow-x-auto border-t border-line">
          <table className="data-table [&_td]:px-2 [&_td]:py-1.5 [&_th]:px-2 [&_th]:py-1.5">
            <thead>
              <tr>
                <th className="num">#</th>
                <th>Model</th>
                <th>Requests today</th>
                <th className="num">Req/min</th>
                <th className="num">Tokens/min</th>
              </tr>
            </thead>
            <tbody>
              {models.map((m) => {
                const current = m.model === agent.currentModel;
                return (
                  <tr key={`${m.model}:${m.rung}`} className={clsx(current && "bg-accent-soft/60")}>
                    <td className="num text-ink-mute">{m.rung}</td>
                    <td className="whitespace-nowrap text-xs text-ink">
                      {m.model.replace(/^gemini-/, "")}
                      {current && <span className="ml-1.5 text-accent">in use</span>}
                    </td>
                    <td>
                      <QuotaMeter value={m.rpd} max={m.rpdLimit} />
                    </td>
                    <td className={clsx("num", m.rpmLimit && m.rpm >= m.rpmLimit * 0.8 ? "text-warn" : "")}>
                      {m.rpm}/{m.rpmLimit}
                    </td>
                    <td className={clsx("num", m.tpmLimit && m.tpm >= m.tpmLimit * 0.8 ? "text-warn" : "")}>
                      {compact(m.tpm)}/{compact(m.tpmLimit)}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}

/** Inline daily-quota meter: accent, then warning past 80%, then danger at the cap. */
function QuotaMeter({ value, max }: { value: number; max: number }) {
  const ratio = max ? value / max : 0;
  const pct = Math.max(0, Math.min(100, ratio * 100));
  const fill = ratio >= 1 ? "bg-viz-critical" : ratio >= 0.8 ? "bg-viz-warning" : "bg-viz-1";
  const track = ratio >= 1 ? "bg-viz-critical/15" : ratio >= 0.8 ? "bg-viz-warning/25" : "bg-viz-1/15";
  return (
    <div className="flex items-center gap-2">
      <div className={clsx("h-1.5 w-12 shrink-0 overflow-hidden rounded-sm", track)}>
        <div className={clsx("h-full rounded-sm", fill)} style={{ width: `${pct}%` }} />
      </div>
      <span className={clsx("tabular-nums", ratio >= 1 ? "text-bad" : ratio >= 0.8 ? "text-warn" : "text-ink-soft")}>
        {value}/{max}
      </span>
    </div>
  );
}

/**
 * Mean wall-clock build time per strategy, plus a live bar per strategy that is
 * building now. Each bar is anchored to its cache entry's server `startedAt`
 * and scaled against its own lane's average.
 */
function StrategyTimingCard({
  avgStrategyMs,
  strategiesProcessed,
  byWorkflow,
}: {
  avgStrategyMs: number;
  strategiesProcessed: number;
  byWorkflow: TelemetryRollup["byWorkflow"];
}) {
  const runtime = useRuntime();
  // `buildingEntries` spans every batch; `entries` is page-budgeted to each
  // lane's newest batch and would miss strategies still building in an older one.
  // With no backend running, a "building" row is an interrupted build, not a
  // live one, so it gets no progress bar.
  const building = runtime.active
    ? (runtime.cache.buildingEntries ?? []).filter((entry) => entry.startedAt)
    : [];
  // Each in-flight bar is most accurate against its own lane's mean build time;
  // fall back to the pooled average before a lane has timed any strategy.
  const estimateFor = (workflowId: string) =>
    byWorkflow.find((w) => w.workflowId === workflowId)?.avgStrategyMs || avgStrategyMs;
  const queued = runtime.cache.queued;

  return (
    <Card className="p-5 sm:p-6">
      <SectionTitle
        title="Build time per strategy"
        description="Mean wall-clock time from the first builder call to the final verdict."
      />
      <div className="flex flex-wrap items-baseline gap-x-4 gap-y-1">
        <div className="text-3xl font-semibold text-ink">{fmtDuration(avgStrategyMs)}</div>
        <div className="text-xs text-ink-mute">
          over {fmtInt(strategiesProcessed)} strategies · {building.length} building now
        </div>
      </div>

      {building.length > 0 ? (
        <div className="mt-5 space-y-4">
          {building.map((entry) => (
            <StrategyProgressBar
              key={`${entry.batchId}-${entry.position}`}
              startedAt={entry.startedAt}
              estimateMs={estimateFor(entry.workflowId) || FALLBACK_BUILD_MS}
              label={
                <>
                  <span className="font-medium text-ink">Workflow {entry.workflowId}</span> · {entry.strategyName}
                </>
              }
              caption={`estimated against Workflow ${entry.workflowId}'s average build time`}
            />
          ))}
        </div>
      ) : (
        <p className="mt-4 text-[13px] text-ink-mute">
          {runtime.active
            ? `No strategy is building right now${queued ? ` (${queued} queued)` : ""}.`
            : "The backend is not running, so nothing is building."}
        </p>
      )}
    </Card>
  );
}

/** 250000 -> "250K": quota figures, where the decimal in fmtTokens is noise. */
function compact(value: number): string {
  return Intl.NumberFormat("en", { notation: "compact", maximumFractionDigits: 1 }).format(value);
}

function formatDuration(ms: number): string {
  if (!Number.isFinite(ms) || ms <= 0) return "—";
  return ms >= 1_000 ? `${(ms / 1_000).toFixed(1)}s` : `${Math.round(ms)}ms`;
}

function Timing({ label, value }: { label: string; value: string }) {
  return (
    <div className="min-w-0">
      <dt className="text-ink-mute">{label}</dt>
      <dd className="mt-0.5 truncate font-medium tabular-nums text-ink">{value}</dd>
    </div>
  );
}

/**
 * Search-first discovery. Tavily is the only active URL finder (TAVILY_ONLY=1);
 * the Research Agent's Gemini key is spent on summarization only. Numbers come
 * from the durable frontier and usage tables, so they survive loop restarts.
 */
function DiscoveryCard({ discovery }: { discovery?: TelemetryRollup["discovery"] }) {
  const d = discovery;
  const survivalPct = d && d.urlsAdded ? Math.round((d.urlsSurvived / d.urlsAdded) * 100) : 0;
  return (
    <Card className="p-5 sm:p-6">
      <SectionTitle
        title="Tavily search and the article frontier"
        description="Tavily is the only active search provider. Found URLs queue in the frontier, are fetched best-first, and must pass the content gate before the Research Agent summarizes them."
      />
      <div className="mb-5 max-w-xl">
        {d?.dailyCap ? (
          <Gauge label="Billed Tavily calls today (UTC)" value={d.callsToday} max={d.dailyCap} />
        ) : (
          <div className="text-[13px] text-ink-soft">
            <span className="font-medium text-ink">{fmtInt(d?.callsToday ?? 0)}</span> billed Tavily calls today (UTC); no daily cap is set.
          </div>
        )}
        {d?.exhaustedToday && (
          <p className="mt-2 text-xs text-bad">Tavily reported its plan quota spent today; searching resumes tomorrow (UTC).</p>
        )}
      </div>
      <dl className="grid grid-cols-2 gap-px overflow-hidden rounded-md border border-line bg-line sm:grid-cols-4">
        <ProviderMetric label="Distinct queries run" value={fmtInt(d?.queries ?? 0)} />
        <ProviderMetric label="URLs found, all time" value={fmtInt(d?.urlsAdded ?? 0)} />
        <ProviderMetric label="Passed quality gate" value={`${fmtInt(d?.urlsSurvived ?? 0)} (${survivalPct}%)`} />
        <ProviderMetric label="Last search" value={d?.lastQueryAt ? timeAgo(d.lastQueryAt) : "never"} />
        <ProviderMetric label="URLs queued today" value={fmtInt(d?.addedToday ?? 0)} />
        <ProviderMetric label="Frontier pending" value={fmtInt(d?.frontier.pending ?? 0)} />
        <ProviderMetric label="Fetched / rejected / dead" value={`${d?.frontier.fetched ?? 0} / ${d?.frontier.rejected ?? 0} / ${d?.frontier.dead ?? 0}`} />
        <ProviderMetric label="Docs cached / used" value={`${d?.docs.cached ?? 0} / ${d?.docs.used ?? 0}`} />
      </dl>
      <p className="mt-4 max-w-4xl text-xs leading-5 text-ink-mute">
        The cap comes from TAVILY_DAILY_CAP and the count is the backend&apos;s own ledger, shared by both
        workflows and kept across restarts. Keyless backends, feeds, GitHub search, grounded search and the legacy
        site crawl are parked
        {d && d.frontier.parked > 0 ? `; ${fmtInt(d.frontier.parked)} frontier rows they queued earlier are left undrained` : ""}.
      </p>
    </Card>
  );
}

function ProviderMetric({ label, value }: { label: string; value: string }) {
  return (
    <div className="bg-surface px-3 py-2.5">
      <dt className="text-xs text-ink-mute">{label}</dt>
      <dd className="mt-0.5 text-base font-semibold text-ink">{value}</dd>
    </div>
  );
}
