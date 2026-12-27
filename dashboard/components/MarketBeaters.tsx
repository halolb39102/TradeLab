"use client";

import { useMemo, useState } from "react";
import clsx from "clsx";
import { ExternalLink, Search } from "lucide-react";
import { useData } from "./useData";
import { useRuntime } from "./RuntimeProvider";
import { Card, Chip, SectionTitle } from "./ui";
import { StrategyDetailModal } from "./StrategyDetailModal";
import { benchmarkVerdict } from "@/lib/benchmark";
import { fmtInt, fmtNum, fmtSignedPct, timeAgo } from "@/lib/format";
import type { StrategySummary } from "@/lib/types";

type SortKey = "return" | "sharpe";

export function MarketBeaterSearch({
  value,
  onChange,
}: {
  value: string;
  onChange: (value: string) => void;
}) {
  return (
    <div className="relative w-full sm:w-72">
      <Search className="pointer-events-none absolute left-2.5 top-1/2 h-4 w-4 -translate-y-1/2 text-ink-mute" />
      <input
        value={value}
        onChange={(event) => onChange(event.target.value)}
        placeholder="Search strategy, asset, or class"
        aria-label="Search accepted strategies"
        className="input pl-8"
      />
    </div>
  );
}

export function MarketBeaters({ query: externalQuery }: { query?: string }) {
  const runtime = useRuntime();
  const { data } = useData<{ strategies: StrategySummary[] }>(
    "/api/strategies",
    runtime.active,
  );
  const [openId, setOpenId] = useState<string | null>(null);
  const [ownQuery, setOwnQuery] = useState("");
  const [sort, setSort] = useState<SortKey>("return");
  // Controlled when the page hosts the search bar (e.g. in its header);
  // otherwise the component renders its own search field.
  const controlled = externalQuery !== undefined;
  const query = controlled ? externalQuery : ownQuery;
  const accepted = useMemo(() => {
    const q = query.trim().toLowerCase();
    return (data?.strategies ?? []).filter((s) =>
      s.passesFilters && (!q || [
        s.name, s.family, s.assetClass, s.dataProvider, ...s.assetBatch,
      ].join(" ").toLowerCase().includes(q))
    );
  }, [data, query]);
  const rows = useMemo(
    () => [...accepted].sort((a, b) =>
      sort === "sharpe" ? b.oosSharpe - a.oosSharpe : b.oosReturnPct - a.oosReturnPct),
    [accepted, sort],
  );

  return (
    <>
      <Card className="p-5 sm:p-6">
        <SectionTitle
          title="Accepted strategies"
          description="Cleared all three gates and the lockbox. Figures are out-of-sample batch averages; open a row for charts and the full evidence."
          right={
            <>
              {!controlled && <MarketBeaterSearch value={ownQuery} onChange={setOwnQuery} />}
              <div className="flex gap-1" role="group" aria-label="Sort accepted strategies">
                <button type="button" onClick={() => setSort("return")} aria-pressed={sort === "return"} className={clsx("seg focusable", sort === "return" && "seg-active")}>
                  OOS return
                </button>
                <button type="button" onClick={() => setSort("sharpe")} aria-pressed={sort === "sharpe"} className={clsx("seg focusable", sort === "sharpe" && "seg-active")}>
                  OOS Sharpe
                </button>
              </div>
            </>
          }
        />
        {rows.length ? (
          <div className="overflow-x-auto rounded-md border border-line">
            <table className="data-table min-w-[960px]">
              <thead>
                <tr>
                  <th className="w-8 num">#</th>
                  <th>Strategy</th>
                  <th className="num">OOS return</th>
                  <th className="num">OOS Sharpe</th>
                  <th>vs buy-and-hold</th>
                  <th className="num">Max drawdown</th>
                  <th className="num">OOS trades</th>
                  <th>Robustness</th>
                  <th>Lockbox</th>
                </tr>
              </thead>
              <tbody>
                {rows.map((s, i) => (
                  <StrategyRow key={s.id} s={s} rank={i + 1} onOpen={() => setOpenId(s.id)} />
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <div className="rounded-md border border-dashed border-line-strong px-4 py-8 text-center text-[13px] text-ink-soft">
            {query.trim()
              ? "No accepted strategy matches this search."
              : "No strategy has cleared every gate yet. Strategies that ran and failed are listed under Rejected."}
          </div>
        )}
      </Card>

      {openId && (
        <StrategyDetailModal id={openId} onClose={() => setOpenId(null)} />
      )}
    </>
  );
}

function StrategyRow({
  s,
  rank,
  onOpen,
}: {
  s: StrategySummary;
  rank: number;
  onOpen: () => void;
}) {
  const sourceUrl = /^https?:\/\//i.test(s.sourceUrl) ? s.sourceUrl : "";
  const verdict = benchmarkVerdict(s);
  return (
    <tr className="hover:bg-subtle/60">
      <td className="num text-ink-mute">{rank}</td>
      <td className="min-w-[16rem]">
        <button type="button" onClick={onOpen} className="focusable rounded text-left font-medium text-ink hover:text-accent hover:underline">
          {s.name}
        </button>
        <div className="mt-0.5 flex flex-wrap items-center gap-x-1.5 text-xs text-ink-mute">
          <span>{s.assetClass}</span>
          <span aria-hidden>·</span>
          <span>{s.batchSize} {s.batchSize === 1 ? "asset" : "assets"}</span>
          <span aria-hidden>·</span>
          <span>{s.family}</span>
          <span aria-hidden>·</span>
          <span>{timeAgo(s.ts)}</span>
          {sourceUrl && (
            <a href={sourceUrl} target="_blank" rel="noreferrer" className="inline-flex items-center gap-0.5 text-accent hover:underline" title={s.sourceTitle || sourceUrl}>
              source <ExternalLink className="h-3 w-3" />
            </a>
          )}
        </div>
      </td>
      <td className={clsx("num font-medium", s.oosReturnPct < 0 ? "text-bad" : "text-ok")}>{fmtSignedPct(s.oosReturnPct)}</td>
      <td className="num text-ink">{fmtNum(s.oosSharpe)}</td>
      <td title={verdict.text}>
        <div className={verdict.beat ? "text-ok" : "text-bad"}>{verdict.short}</div>
        <div className="text-xs text-ink-mute">buy-and-hold {fmtSignedPct(s.marketReturnPct)}</div>
      </td>
      <td className="num">{fmtSignedPct(s.oosMaxDrawdownPct)}</td>
      <td className="num">
        <div className="text-ink">{fmtInt(s.oosTotalTrades)}</div>
        <div className="text-xs text-ink-mute">{fmtInt(s.oosTrades)} per asset</div>
      </td>
      <td>
        <Chip tone={s.robustnessPass === true ? "ok" : s.robustnessPass === false ? "bad" : "neutral"}>
          {s.robustnessPass === true ? "Passed" : s.robustnessPass === false ? "Failed" : "Pending"}
        </Chip>
      </td>
      <td>
        <Chip tone={s.globalLockboxPass ? "ok" : "bad"}>{s.globalLockboxPass ? "Passed" : "Failed"}</Chip>
      </td>
    </tr>
  );
}
