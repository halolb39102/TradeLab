"use client";

import { useMemo, useState } from "react";
import { Search } from "lucide-react";
import { useData } from "./useData";
import { useRuntime } from "./RuntimeProvider";
import { Card, Chip, SectionTitle } from "./ui";
import { timeAgo } from "@/lib/format";
import type { FetchFailuresPayload } from "@/lib/types";

/** Live feed of research-scanner URL fetch failures (403/404/timeouts). */
export function FetchFailuresFeed() {
  const runtime = useRuntime();
  const { data } = useData<FetchFailuresPayload>("/api/fetch-failures", runtime.active);
  const [query, setQuery] = useState("");
  const failures = useMemo(() => {
    const q = query.trim().toLowerCase();
    return (data?.failures ?? []).filter((failure) => !q || [
      failure.domain, failure.url, failure.status, failure.error,
    ].join(" ").toLowerCase().includes(q));
  }, [data, query]);
  const byDomain = data?.byDomain ?? [];

  return (
    <Card className="p-5 sm:p-6">
      <SectionTitle
        title="Scanner fetch failures"
        description="Article URLs the scanner could not download: blocked, missing, or timed out. Permanently failing domains are blocklisted."
        right={<span className="text-[13px] text-ink-soft"><span className="font-semibold text-ink">{data?.total ?? 0}</span> recorded</span>}
      />
      <div className="relative mb-3">
        <Search className="pointer-events-none absolute left-2.5 top-1/2 h-4 w-4 -translate-y-1/2 text-ink-mute" />
        <input
          value={query}
          onChange={(event) => setQuery(event.target.value)}
          placeholder="Search URL, domain, status, or error"
          aria-label="Search fetch failures"
          className="input pl-8"
        />
      </div>
      {byDomain.length > 0 && (
        <div className="mb-3 flex flex-wrap gap-1">
          {byDomain.map((d) => (
            <Chip key={d.domain} tone="neutral">
              {d.domain} · {d.count}
              {d.lastStatus != null ? ` · HTTP ${d.lastStatus}` : ""}
            </Chip>
          ))}
        </div>
      )}
      {failures.length ? (
        <ul className="divide-y divide-line rounded-md border border-line">
          {failures.map((f) => (
            <li key={f.id} className="px-4 py-3">
              <div className="flex flex-wrap items-baseline justify-between gap-x-3 gap-y-1">
                <div className="min-w-0 truncate text-[13px] font-medium text-ink">{f.domain || "(unknown domain)"}</div>
                <span className="shrink-0 text-xs text-ink-mute">{timeAgo(f.ts)}</span>
              </div>
              <div className="mt-0.5 truncate font-mono text-xs text-ink-mute" title={f.url}>{f.url}</div>
              {(f.status != null || f.permanent) && (
                <div className="mt-1.5 flex flex-wrap gap-1">
                  {f.status != null && <Chip tone="warn">HTTP {f.status}</Chip>}
                  {f.permanent && <Chip tone="bad">Blocklisted</Chip>}
                </div>
              )}
              {f.error && (
                <pre className="mt-2 max-h-20 overflow-auto whitespace-pre-wrap rounded-md border border-line bg-subtle p-2 font-mono text-xs leading-5 text-ink-soft">
                  {f.error}
                </pre>
              )}
            </li>
          ))}
        </ul>
      ) : (
        <div className="rounded-md border border-dashed border-line-strong px-4 py-8 text-center text-[13px] text-ink-soft">
          {query ? "Nothing matches this search." : "No fetch failures recorded. Blocked or unreachable URLs appear here."}
        </div>
      )}
    </Card>
  );
}
