"use client";

import { useMemo, useState } from "react";
import clsx from "clsx";
import Link from "next/link";
import { ExternalLink, Search } from "lucide-react";
import { useData } from "./useData";
import { useRuntime } from "./RuntimeProvider";
import { Card, Chip, SectionTitle } from "./ui";
import { StrategyDetailModal } from "./StrategyDetailModal";
import { fmtDateRange, fmtDays, fmtRange, fmtRangeInt, fmtRangePct, timeAgo } from "@/lib/format";
import type { StrategySummary } from "@/lib/types";

const TOP_N = 50;

export function RejectedStrategies() {
  const runtime = useRuntime();
  const { data } = useData<{ strategies: StrategySummary[] }>(
    "/api/strategies",
    runtime.active,
  );
  const [openId, setOpenId] = useState<string | null>(null);
  const [family, setFamily] = useState<string>("all");
  const [query, setQuery] = useState("");
  const [showAll, setShowAll] = useState(false);

  // Most recent rejections first — the freshly discarded ones are what a
  // researcher is actually scanning for.
  const rejected = useMemo(
    () =>
      (data?.strategies ?? [])
        .filter((s) => !s.passesFilters)
        .sort((a, b) => (b.ts > a.ts ? 1 : b.ts < a.ts ? -1 : 0)),
    [data],
  );

  // All rejected strategies (collapsed per strategy, not per asset) — drives the
  // filter counts so they read in strategies, not asset runs.
  const allGroups = useMemo(() => groupByStrategy(rejected), [rejected]);

  const families = useMemo(() => {
    const counts = new Map<string, number>();
    for (const g of allGroups) counts.set(g.family, (counts.get(g.family) ?? 0) + 1);
    return [...counts.entries()].sort((a, b) => b[1] - a[1]);
  }, [allGroups]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return rejected.filter((s) => {
      if (family !== "all" && s.family !== family) return false;
      if (q && !`${s.name} ${s.assetBatch.join(" ")} ${s.assetClass} ${s.family} ${s.sourceTitle}`.toLowerCase().includes(q))
        return false;
      return true;
    });
  }, [rejected, family, query]);

  // One row per strategy: collapse the per-asset runs (same strategy tested on
  // many symbols) into a single group keyed by strategyId (falling back to name).
  // Strategies that cleared the viability gate float to the top (stable sort
  // keeps the freshest-first order within each tier).
  const groups = useMemo(
    () =>
      groupByStrategy(filtered).sort(
        (a, b) => Number(b.passedViability) - Number(a.passedViability),
      ),
    [filtered],
  );

  const visible = showAll ? groups : groups.slice(0, TOP_N);
  const hiddenCount = groups.length - visible.length;
  const viable = allGroups.filter((g) => g.passedViability).length;

  return (
    <>
      <Card className="p-5 sm:p-6">
        <SectionTitle
          title={`${allGroups.length} rejected strategies`}
          description={
            <>
              Each one produced backtest metrics and failed a named financial gate; {viable} got past
              viability first and are listed on top.{" "}
              <Link href="/failures" className="focusable rounded text-accent hover:underline">
                Code and LLM failures are listed separately.
              </Link>
            </>
          }
        />

        <div className="mb-4 flex flex-wrap items-center gap-2">
          <div className="flex flex-wrap gap-1" role="group" aria-label="Filter by family">
            <FilterButton
              label="All"
              count={allGroups.length}
              active={family === "all"}
              onClick={() => {
                setFamily("all");
                setShowAll(false);
              }}
            />
            {families.map(([fam, count]) => (
              <FilterButton
                key={fam}
                label={fam}
                count={count}
                active={family === fam}
                onClick={() => {
                  setFamily(fam);
                  setShowAll(false);
                }}
              />
            ))}
          </div>
          <div className="relative w-full sm:ml-auto sm:w-60">
            <Search className="pointer-events-none absolute left-2.5 top-1/2 h-4 w-4 -translate-y-1/2 text-ink-mute" />
            <input
              value={query}
              onChange={(e) => {
                setQuery(e.target.value);
                setShowAll(false);
              }}
              placeholder="Search name, asset, class"
              aria-label="Search rejected strategies"
              className="input pl-8"
            />
          </div>
        </div>

        {groups.length === 0 ? (
          <div className="rounded-md border border-dashed border-line-strong px-4 py-8 text-center text-[13px] text-ink-soft">
            {allGroups.length === 0 ? "No strategy has been rejected yet." : "Nothing matches this filter."}
          </div>
        ) : (
          <div className="overflow-x-auto rounded-md border border-line">
            <table className="data-table min-w-[1040px]">
              <thead>
                <tr>
                  <th>Strategy</th>
                  <th>Rejected at</th>
                  <th className="num">OOS return</th>
                  <th className="num">OOS Sharpe</th>
                  <th className="num" title="Average trades per asset in each window">Trades IS / OOS / holdout</th>
                  <th className="num">Bull regime</th>
                  <th className="num">Bear regime</th>
                </tr>
              </thead>
              <tbody>
                {visible.map((g) => (
                  <RejectedRow key={g.key} group={g} onOpen={setOpenId} />
                ))}
              </tbody>
            </table>
          </div>
        )}

        {(hiddenCount > 0 || (showAll && groups.length > TOP_N)) && (
          <div className="mt-4 text-center">
            <button onClick={() => setShowAll((value) => !value)} className="btn focusable">
              {showAll ? "Show fewer" : `Show all ${groups.length}`}
            </button>
          </div>
        )}
      </Card>

      {openId && (
        <StrategyDetailModal id={openId} onClose={() => setOpenId(null)} />
      )}
    </>
  );
}

function FilterButton({
  label,
  count,
  active,
  onClick,
}: {
  label: string;
  count: number;
  active: boolean;
  onClick: () => void;
}) {
  return (
    <button onClick={onClick} aria-pressed={active} className={clsx("seg focusable", active && "seg-active")}>
      {label} <span className="tabular-nums opacity-70">{count}</span>
    </button>
  );
}

interface StrategyGroup {
  key: string;
  name: string;
  family: string;
  dataProvider: string;
  // True once any run of this strategy reached the optimization cycles
  // (cycle_number >= 2), i.e. it cleared the viability gate before being
  // rejected by the OOS filters.
  passedViability: boolean;
  rows: StrategySummary[];
}

// Collapse per-asset runs into one group per strategy. Strategies are identified
// by strategyId; rows missing it fall back to name so they still group sensibly.
// Groups keep the freshest-first order of the rows handed in.
function groupByStrategy(rows: StrategySummary[]): StrategyGroup[] {
  const map = new Map<string, StrategyGroup>();
  for (const s of rows) {
    const key = s.strategyId ?? `name:${s.name}`;
    let g = map.get(key);
    if (!g) {
      g = {
        key,
        name: s.name,
        family: s.family,
        dataProvider: s.dataProvider,
        passedViability: false,
        rows: [],
      };
      map.set(key, g);
    }
    g.rows.push(s);
    if (s.cycleNumber >= 2) g.passedViability = true;
  }
  return [...map.values()];
}

/**
 * A regime return only means something when trades closed in that regime; with
 * none it renders as a dash rather than a fake "+0.00%".
 */
function RegimeCell({ returns, trades }: { returns: number[]; trades: number[] }) {
  const total = trades.reduce((sum, n) => sum + n, 0);
  if (!total) return <td className="num text-ink-mute">no trades</td>;
  const lo = Math.min(...returns);
  return (
    <td className="num">
      <div className={lo < 0 ? "text-bad" : "text-ok"}>{fmtRangePct(returns)}</div>
      <div className="text-xs text-ink-mute">{fmtRangeInt(trades)} trades</div>
    </td>
  );
}

function RejectedRow({
  group,
  onOpen,
}: {
  group: StrategyGroup;
  onOpen: (id: string) => void;
}) {
  const batchSize = Math.max(...group.rows.map((row) => row.batchSize));
  const reasons = [...new Set(group.rows.map((s) => s.rejectReason ?? "Failed a gate"))];
  const gates = [...new Set(group.rows.map((s) => s.rejectionGateLabel ?? "Financial gate"))];
  const source = group.rows.find((row) => /^https?:\/\//i.test(row.sourceUrl));
  const newest = group.rows[0];
  const starts = group.rows.map((row) => row.backtestStart).filter(Boolean);
  const ends = group.rows.map((row) => row.backtestEnd).filter(Boolean);
  const backtestStart = starts.sort().at(-1) ?? "";
  const backtestEnd = ends.sort().at(0) ?? "";
  const requestedDays = Math.max(...group.rows.map((row) => row.lookbackDays ?? 0));
  const returns = group.rows.map((row) => row.oosReturnPct);
  // The holdout is opened only for finalists that finished all 12 iterations;
  // for everything else its zero trade count means "never run".
  const holdoutRan = group.rows.some((row) => row.completedIterations >= 12);
  const reached = Math.max(...group.rows.map((row) => row.cycleNumber));
  return (
    <tr className="hover:bg-subtle/60">
      <td className="min-w-[15rem]">
        <button type="button" onClick={() => onOpen(newest.id)} className="focusable rounded text-left font-medium text-ink hover:text-accent hover:underline">
          {group.name}
        </button>
        <div className="mt-0.5 text-xs leading-5 text-ink-mute">
          {group.family} · {newest?.assetClass ?? "unknown"} · {batchSize} {batchSize === 1 ? "asset" : "assets"} · {group.dataProvider}
        </div>
        <div className="text-xs leading-5 text-ink-mute">
          {backtestStart ? fmtDateRange(backtestStart, backtestEnd) : `${fmtDays(requestedDays)} requested`}
          {newest?.ts ? ` · ${timeAgo(newest.ts)}` : ""}
          {source && (
            <>
              {" · "}
              <a href={source.sourceUrl} target="_blank" rel="noreferrer" className="inline-flex items-center gap-0.5 text-accent hover:underline" title={source.sourceTitle || source.sourceUrl}>
                source <ExternalLink className="h-3 w-3" />
              </a>
            </>
          )}
        </div>
      </td>
      <td className="min-w-[14rem] max-w-[20rem]">
        <div className="flex flex-wrap items-center gap-1">
          {gates.map((gate) => <Chip key={gate} tone="bad">{gate}</Chip>)}
          <span className="text-xs text-ink-mute">cycle {reached} of 3</span>
        </div>
        <div className="mt-1 line-clamp-2 text-xs leading-5 text-ink-soft" title={reasons.join("\n")}>
          {reasons[0]}
        </div>
      </td>
      <td className={clsx("num font-medium", Math.min(...returns) < 0 ? "text-bad" : "text-ok")}>
        {fmtRangePct(returns)}
      </td>
      <td className="num text-ink">{fmtRange(group.rows.map((row) => row.oosSharpe))}</td>
      <td className="num whitespace-nowrap">
        {fmtRangeInt(group.rows.map((row) => row.isTrades))}
        <span className="text-ink-mute"> / </span>
        {fmtRangeInt(group.rows.map((row) => row.oosTrades))}
        <span className="text-ink-mute"> / </span>
        {holdoutRan ? fmtRangeInt(group.rows.map((row) => row.holdoutTrades)) : <span className="text-ink-mute">not run</span>}
      </td>
      <RegimeCell returns={group.rows.map((row) => row.oosBullReturnPct)} trades={group.rows.map((row) => row.oosBullTrades)} />
      <RegimeCell returns={group.rows.map((row) => row.oosBearReturnPct)} trades={group.rows.map((row) => row.oosBearTrades)} />
    </tr>
  );
}
