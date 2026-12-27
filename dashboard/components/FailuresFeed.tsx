"use client";

import { useMemo, useState } from "react";
import clsx from "clsx";
import Link from "next/link";
import { ExternalLink, Search } from "lucide-react";
import { useData } from "./useData";
import { useRuntime } from "./RuntimeProvider";
import { Card, Chip, SectionTitle } from "./ui";
import { timeAgo } from "@/lib/format";
import type { FailuresPayload, StrategyFailure } from "@/lib/types";

type FailureFilter = "all" | StrategyFailure["category"];

const CATEGORY_META: Record<StrategyFailure["category"], { label: string; tone: "bad" | "warn" | "info" | "neutral" }> = {
  llm_syntax: { label: "LLM syntax", tone: "bad" },
  financial_gate: { label: "Financial gate", tone: "warn" },
  data_source: { label: "Market data", tone: "info" },
  input_validation: { label: "Validation", tone: "warn" },
  runtime: { label: "Runtime", tone: "neutral" },
};

/** Live feed of strategy failures/errors as the backend records them. */
export function FailuresFeed() {
  const runtime = useRuntime();
  // Refetch on every backend write while active; one fetch when idle so a
  // returning visitor still sees the latest failures.
  const { data } = useData<FailuresPayload>("/api/failures", runtime.active);
  const [query, setQuery] = useState("");
  const [category, setCategory] = useState<FailureFilter>("all");
  const categoryCounts = useMemo(() => {
    const counts = new Map<StrategyFailure["category"], number>();
    for (const failure of data?.failures ?? []) {
      counts.set(failure.category, (counts.get(failure.category) ?? 0) + 1);
    }
    return counts;
  }, [data]);
  const failures = useMemo(() => {
    const q = query.trim().toLowerCase();
    return (data?.failures ?? []).filter((failure) => {
      if (category !== "all" && failure.category !== category) return false;
      return !q || [
        failure.name, failure.strategyId, failure.stage, failure.status,
        failure.error, failure.sourceUrl, failure.categoryLabel, failure.origin,
      ].join(" ").toLowerCase().includes(q);
    });
  }, [category, data, query]);

  return (
    <Card className="p-5 sm:p-6">
      <SectionTitle
        title="Build and execution failures"
        description={
          <>
            An LLM syntax error means the generated code never compiled, so it says nothing about profitability. A
            financial-gate entry here was proven untradeable by a labeled proxy before a full build;{" "}
            <Link href="/rejected" className="focusable rounded text-accent hover:underline">completed rejections are under Rejected</Link>.
          </>
        }
        right={<span className="text-[13px] text-ink-soft"><span className="font-semibold text-ink">{data?.total ?? 0}</span> recorded</span>}
      />
      <div className="mb-3 flex flex-wrap gap-1" role="group" aria-label="Failure category filters">
        <CategoryButton label="All" count={data?.failures.length ?? 0} active={category === "all"} onClick={() => setCategory("all")} />
        {(Object.keys(CATEGORY_META) as StrategyFailure["category"][]).map((key) => {
          const count = categoryCounts.get(key) ?? 0;
          return count > 0 ? (
            <CategoryButton key={key} label={CATEGORY_META[key].label} count={count} active={category === key} onClick={() => setCategory(key)} />
          ) : null;
        })}
      </div>
      <div className="relative mb-3">
        <Search className="pointer-events-none absolute left-2.5 top-1/2 h-4 w-4 -translate-y-1/2 text-ink-mute" />
        <input
          value={query}
          onChange={(event) => setQuery(event.target.value)}
          placeholder="Search strategy failures"
          aria-label="Search strategy failures"
          className="input pl-8"
        />
      </div>
      {failures.length ? (
        <ul className="divide-y divide-line rounded-md border border-line">
          {failures.map((f) => (
            <li key={f.id} className="px-4 py-3">
              <div className="flex flex-wrap items-baseline justify-between gap-x-3 gap-y-1">
                <div className="min-w-0 break-words text-[13px] font-medium text-ink">{f.name}</div>
                <span className="shrink-0 text-xs text-ink-mute">{timeAgo(f.ts)}</span>
              </div>
              <div className="mt-1 flex flex-wrap items-center gap-1">
                <Chip tone={CATEGORY_META[f.category].tone}>{f.categoryLabel}</Chip>
                {f.stage && <Chip tone="neutral">Stage: {f.stage}</Chip>}
                {f.status && <Chip tone="neutral">{f.status}</Chip>}
              </div>
              <p className="mt-2 text-[13px] leading-5 text-ink-soft">
                <span className="font-medium text-ink">From {f.origin}.</span> {f.explanation}
              </p>
              {/^https?:\/\//i.test(f.sourceUrl) && (
                <a href={f.sourceUrl} target="_blank" rel="noreferrer" className="focusable mt-1.5 inline-flex items-center gap-1 rounded text-xs text-accent hover:underline">
                  Source article <ExternalLink className="h-3 w-3" />
                </a>
              )}
              {f.error && (
                <details className="mt-2">
                  <summary className="focusable cursor-pointer rounded text-xs font-medium text-ink-soft hover:text-ink">Raw error</summary>
                  <pre className="mt-1.5 max-h-40 overflow-auto whitespace-pre-wrap rounded-md border border-line bg-subtle p-2.5 font-mono text-xs leading-5 text-bad">{f.error}</pre>
                </details>
              )}
            </li>
          ))}
        </ul>
      ) : (
        <div className="rounded-md border border-dashed border-line-strong px-4 py-8 text-center text-[13px] text-ink-soft">
          {query ? "Nothing matches this search." : "No strategy failures recorded. Errors appear here as they happen."}
        </div>
      )}
    </Card>
  );
}

function CategoryButton({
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
    <button type="button" onClick={onClick} aria-pressed={active} className={clsx("seg focusable", active && "seg-active")}>
      {label} <span className="tabular-nums opacity-70">{count}</span>
    </button>
  );
}
