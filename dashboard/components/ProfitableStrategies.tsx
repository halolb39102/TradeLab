"use client";

import { useMemo, useState } from "react";
import clsx from "clsx";
import { ExternalLink, Search } from "lucide-react";
import { useData } from "./useData";
import { useRuntime } from "./RuntimeProvider";
import { Card, Chip, SectionTitle } from "./ui";
import { StrategyDetailModal } from "./StrategyDetailModal";
import { benchmarkVerdict } from "@/lib/benchmark";
import {
  fmtDateRange, fmtDays, fmtNum, fmtRange, fmtRangeInt, fmtRangePct, fmtSignedPct, timeAgo,
} from "@/lib/format";
import type { StrategySummary } from "@/lib/types";

const TOP_N = 50;

type SortMode = "return" | "sharpe" | "newest";

export function ProfitableStrategies() {
  const runtime = useRuntime();
  const { data } = useData<{ strategies: StrategySummary[] }>(
    "/api/profitable",
    runtime.active,
  );
  const [openId, setOpenId] = useState<string | null>(null);
  const [family, setFamily] = useState<string>("all");
  const [query, setQuery] = useState("");
  const [sort, setSort] = useState<SortMode>("return");
  const [showAll, setShowAll] = useState(false);

  // Already sorted by the API: oos_return_pct desc, oos_sharpe desc, ts desc.
  const rows = useMemo(() => data?.strategies ?? [], [data]);

  // All profitable rows (collapsed per strategy, not per asset) — drives the
  // filter counts so they read in strategies, not asset runs.
  const allGroups = useMemo(() => groupByStrategy(rows), [rows]);

  const families = useMemo(() => {
    const counts = new Map<string, number>();
    for (const g of allGroups) counts.set(g.family, (counts.get(g.family) ?? 0) + 1);
    return [...counts.entries()].sort((a, b) => b[1] - a[1]);
  }, [allGroups]);

  const filteredRows = useMemo(() => {
    const q = query.trim().toLowerCase();
    return rows.filter((s) => {
      if (family !== "all" && s.family !== family) return false;
      if (
        q &&
        !`${s.name} ${s.assetBatch.join(" ")} ${s.assetClass} ${s.family} ${s.sourceTitle}`
          .toLowerCase()
          .includes(q)
      )
        return false;
      return true;
    });
  }, [rows, family, query]);

  // One row per strategy: collapse the per-asset runs (same strategy tested
  // on many symbols) into a single group keyed by strategyId (falling back to
  // name), then apply the chosen sort across groups.
  const groups = useMemo(
    () => sortGroups(groupByStrategy(filteredRows), sort),
    [filteredRows, sort],
  );

  const visible = showAll ? groups : groups.slice(0, TOP_N);
  const hiddenCount = groups.length - visible.length;
  const survivors = allGroups.filter((g) => g.clearedGate).length;

  return (
    <>
      <Card className="p-5 sm:p-6">
        <SectionTitle
          title={`${allGroups.length} strategies with a positive out-of-sample return`}
          description={`A positive return alone puts a strategy here; ${survivors} of them also cleared every gate. The verdict column says how far each one got.`}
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
          <div className="flex w-full flex-wrap gap-2 sm:ml-auto sm:w-auto">
            <div className="relative min-w-0 flex-1 sm:w-60 sm:flex-none">
              <Search className="pointer-events-none absolute left-2.5 top-1/2 h-4 w-4 -translate-y-1/2 text-ink-mute" />
              <input
                value={query}
                onChange={(e) => {
                  setQuery(e.target.value);
                  setShowAll(false);
                }}
                placeholder="Search name, asset, class, source"
                aria-label="Search profitable strategies"
                className="input pl-8"
              />
            </div>
            <select
              value={sort}
              onChange={(e) => setSort(e.target.value as SortMode)}
              aria-label="Sort strategies"
              className="input w-auto"
            >
              <option value="return">Highest OOS return</option>
              <option value="sharpe">Highest OOS Sharpe</option>
              <option value="newest">Newest</option>
            </select>
          </div>
        </div>

        {groups.length === 0 ? (
          <div className="rounded-md border border-dashed border-line-strong px-4 py-8 text-center text-[13px] text-ink-soft">
            {allGroups.length === 0
              ? "No strategy has recorded a positive out-of-sample return yet."
              : "Nothing matches this filter."}
          </div>
        ) : (
          <div className="overflow-x-auto rounded-md border border-line">
            <table className="data-table min-w-[980px]">
              <thead>
                <tr>
                  <th>Strategy</th>
                  <th>Verdict</th>
                  <th className="num">OOS return</th>
                  <th className="num">OOS Sharpe</th>
                  <th className="num">Max drawdown</th>
                  <th className="num">OOS trades</th>
                  <th>vs buy-and-hold</th>
                  <th>vs SPY</th>
                </tr>
              </thead>
              <tbody>
                {visible.map((g) => (
                  <ProfitRow key={g.key} group={g} onOpen={setOpenId} />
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

      {openId && <StrategyDetailModal id={openId} onClose={() => setOpenId(null)} />}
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

interface ProfitGroup {
  key: string;
  name: string;
  family: string;
  dataProvider: string;
  // True once any row of this strategy passed the Alpha Gate / final
  // selection filters (StrategySummary.passesFilters) — i.e. it is a
  // genuine OOS survivor, not merely a profitable backtest.
  clearedGate: boolean;
  rows: StrategySummary[];
}

// Collapse per-asset runs into one group per strategy. Strategies are
// identified by strategyId; rows missing it fall back to name so they still
// group sensibly. Because the API returns rows sorted by oos_return_pct desc,
// rows[0] of every group is that group's best-return asset.
function groupByStrategy(rows: StrategySummary[]): ProfitGroup[] {
  const map = new Map<string, ProfitGroup>();
  for (const s of rows) {
    const key = s.strategyId ?? `name:${s.name}`;
    let g = map.get(key);
    if (!g) {
      g = {
        key,
        name: s.name,
        family: s.family,
        dataProvider: s.dataProvider,
        clearedGate: false,
        rows: [],
      };
      map.set(key, g);
    }
    g.rows.push(s);
    if (s.passesFilters) g.clearedGate = true;
  }
  return [...map.values()];
}

function bestReturn(g: ProfitGroup): number {
  return Math.max(...g.rows.map((r) => r.oosReturnPct));
}
function bestSharpe(g: ProfitGroup): number {
  return Math.max(...g.rows.map((r) => r.oosSharpe));
}
function newestTs(g: ProfitGroup): string {
  return g.rows.map((r) => r.ts).sort().at(-1) ?? "";
}

function sortGroups(groups: ProfitGroup[], sort: SortMode): ProfitGroup[] {
  const arr = [...groups];
  if (sort === "sharpe") arr.sort((a, b) => bestSharpe(b) - bestSharpe(a));
  else if (sort === "newest")
    arr.sort((a, b) => (newestTs(b) > newestTs(a) ? 1 : newestTs(b) < newestTs(a) ? -1 : 0));
  else arr.sort((a, b) => bestReturn(b) - bestReturn(a));
  return arr;
}

// Picks the asset row that makes the weakest case against a benchmark — i.e.
// the worst delta — so a strategy can never hide underperformance behind a
// stronger sibling asset in the same batch.
function worstBy(rows: StrategySummary[], key: (r: StrategySummary) => number): StrategySummary {
  return rows.reduce((worst, r) => (key(r) < key(worst) ? r : worst), rows[0]);
}

function ProfitRow({
  group,
  onOpen,
}: {
  group: ProfitGroup;
  onOpen: (id: string) => void;
}) {
  const batchSize = Math.max(...group.rows.map((row) => row.batchSize));
  const best = group.rows[0]; // best OOS return asset — API sort guarantees this
  const freshestTs = newestTs(group);
  const source = group.rows.find((row) => /^https?:\/\//i.test(row.sourceUrl));
  const starts = group.rows.map((row) => row.backtestStart).filter(Boolean);
  const ends = group.rows.map((row) => row.backtestEnd).filter(Boolean);
  const backtestStart = starts.sort().at(-1) ?? "";
  const backtestEnd = ends.sort().at(0) ?? "";
  const requestedDays = Math.max(...group.rows.map((row) => row.lookbackDays ?? 0));

  const worstSpyRow = worstBy(group.rows, (r) => r.oosReturnPct - r.spyReturnPct);
  const spyGap = worstSpyRow.oosReturnPct - worstSpyRow.spyReturnPct;
  const worstMarketRow =
    group.rows.find((r) => !r.beatsMarket) ??
    worstBy(group.rows, (r) => r.oosReturnPct - r.marketReturnPct);
  const market = benchmarkVerdict(worstMarketRow);
  const failingRows = group.rows.filter((r) => !r.passesFilters);
  const gates = [...new Set(failingRows.map((r) => r.rejectionGateLabel ?? "Financial gate"))];
  const reasons = [...new Set(failingRows.map((r) => r.rejectReason ?? "No reject reason recorded"))];

  return (
    <tr className="hover:bg-subtle/60">
      <td className="min-w-[15rem]">
        <button type="button" onClick={() => onOpen(best.id)} className="focusable rounded text-left font-medium text-ink hover:text-accent hover:underline">
          {group.name}
        </button>
        <div className="mt-0.5 text-xs leading-5 text-ink-mute">
          {group.family || "Unclassified"} · {best?.assetClass ?? "unknown"} · {batchSize} {batchSize === 1 ? "asset" : "assets"} · {group.dataProvider}
        </div>
        <div className="text-xs leading-5 text-ink-mute">
          {backtestStart ? fmtDateRange(backtestStart, backtestEnd) : `${fmtDays(requestedDays)} requested`}
          {freshestTs ? ` · updated ${timeAgo(freshestTs)}` : ""}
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
      <td className="min-w-[12rem] max-w-[16rem]">
        {group.clearedGate ? (
          <>
            <Chip tone="ok">Survivor</Chip>
            {failingRows.length > 0 && (
              <div className="mt-1 text-xs text-ink-mute">
                {failingRows.length} of {group.rows.length} assets stopped earlier ({gates.join(", ")})
              </div>
            )}
          </>
        ) : (
          <>
            <div className="flex flex-wrap gap-1">
              {gates.map((gate) => <Chip key={gate} tone="warn">{gate}</Chip>)}
            </div>
            <div className="mt-1 line-clamp-2 text-xs leading-5 text-ink-mute" title={reasons.join("\n")}>
              {reasons[0]}
            </div>
          </>
        )}
      </td>
      <td className="num font-medium text-ok">{fmtRangePct(group.rows.map((row) => row.oosReturnPct))}</td>
      <td className="num text-ink">{fmtRange(group.rows.map((row) => row.oosSharpe))}</td>
      <td className="num">{fmtRangePct(group.rows.map((row) => row.oosMaxDrawdownPct))}</td>
      <td className="num">
        <div className="text-ink">{fmtRangeInt(group.rows.map((row) => row.oosTotalTrades))}</div>
        <div className="text-xs text-ink-mute">{fmtRangeInt(group.rows.map((row) => row.oosTrades))} per asset</div>
      </td>
      <td className="whitespace-nowrap" title={market.text}>
        <div className={market.beat ? "text-ok" : "text-bad"}>{market.short}</div>
        <div className="text-xs text-ink-mute">buy-and-hold {fmtSignedPct(worstMarketRow.marketReturnPct)}</div>
      </td>
      <td className="whitespace-nowrap" title={`Strategy ${fmtSignedPct(worstSpyRow.oosReturnPct)} vs SPY ${fmtSignedPct(worstSpyRow.spyReturnPct)}`}>
        <div className={spyGap >= 0 ? "text-ok" : "text-bad"}>{spyGap >= 0 ? "+" : ""}{fmtNum(spyGap)} pts</div>
        <div className="text-xs text-ink-mute">SPY {fmtSignedPct(worstSpyRow.spyReturnPct)}</div>
      </td>
    </tr>
  );
}
