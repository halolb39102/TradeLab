"use client";

import { useEffect } from "react";
import useSWR, { useSWRConfig } from "swr";

const fetcher = (url: string) =>
  fetch(url).then((r) => {
    if (!r.ok) throw new Error(`${r.status}`);
    return r.json();
  });

// Safety-net poll cadence. SSE (useLiveStream) is the primary, instant channel,
// but some proxies between a public viewer and this box — notably Cloudflare's
// throwaway quick tunnel — buffer the SSE body, so events don't arrive live.
// A short poll guarantees near-real-time updates on every network path; a named
// Cloudflare tunnel on a real zone streams SSE fine and this poll rarely fires.
// Tune with NEXT_PUBLIC_DASHBOARD_POLL_MS (0 disables the poll entirely).
const POLL_MS = (() => {
  const raw = Number(process.env.NEXT_PUBLIC_DASHBOARD_POLL_MS);
  return Number.isFinite(raw) && raw >= 0 ? raw : 10_000;
})();

/**
 * Near-real-time data via SSE (see useLiveStream): every backend write triggers
 * an immediate revalidation. The poll here is only a safety net for paths where
 * SSE is unavailable or buffered — short while active, paused while idle.
 */
export function useData<T>(url: string | null, pollingEnabled = true) {
  return useSWR<T>(url, fetcher, {
    refreshInterval: pollingEnabled ? POLL_MS : 0,
    dedupingInterval: 1_000,
    revalidateOnFocus: true,
    revalidateOnReconnect: true,
    shouldRetryOnError: false,
    keepPreviousData: true,
  });
}

/**
 * Subscribe to backend writes over Server-Sent Events and revalidate every SWR
 * cache key whenever the SQLite store changes, so displays update the moment the
 * backend does. Falls back silently to polling if the stream is unavailable.
 */
export function useLiveStream() {
  const { mutate } = useSWRConfig();
  useEffect(() => {
    if (typeof window === "undefined" || typeof EventSource === "undefined") return;
    let source: EventSource | null = null;
    let retry: ReturnType<typeof setTimeout> | null = null;
    let stopped = false;

    const revalidateAll = () => mutate(() => true, undefined, { revalidate: true });

    const connect = () => {
      if (stopped) return;
      source = new EventSource("/api/stream");
      source.addEventListener("changed", revalidateAll);
      source.onerror = () => {
        source?.close();
        source = null;
        // EventSource auto-reconnects, but guard against a closed stream.
        if (!stopped) retry = setTimeout(connect, 5_000);
      };
    };
    connect();

    return () => {
      stopped = true;
      if (retry) clearTimeout(retry);
      source?.close();
    };
  }, [mutate]);
}
