export const fmtPct = (v: number | null | undefined, dp = 2) =>
  v === null || v === undefined || Number.isNaN(v)
    ? "—"
    : `${v >= 0 ? "" : ""}${v.toFixed(dp)}%`;

export const fmtSignedPct = (v: number | null | undefined, dp = 2) =>
  v === null || v === undefined || Number.isNaN(v)
    ? "—"
    : `${v >= 0 ? "+" : ""}${v.toFixed(dp)}%`;

export const fmtNum = (v: number | null | undefined, dp = 2) =>
  v === null || v === undefined || Number.isNaN(v) ? "—" : v.toFixed(dp);

export const fmtInt = (v: number | null | undefined) =>
  v === null || v === undefined || Number.isNaN(v)
    ? "—"
    : Math.round(v).toLocaleString();

export const fmtTokens = (v: number) =>
  v >= 1_000_000
    ? `${(v / 1_000_000).toFixed(2)}M`
    : v >= 1_000
      ? `${(v / 1_000).toFixed(1)}K`
      : String(v);

export const fmtMoney = (v: number) =>
  v.toLocaleString(undefined, {
    style: "currency",
    currency: "USD",
    maximumFractionDigits: 0,
  });

export const fmtDuration = (ms: number) => {
  if (!Number.isFinite(ms) || ms <= 0) return "—";
  if (ms < 1_000) return `${Math.round(ms)}ms`;
  const s = ms / 1_000;
  if (s < 60) return `${s.toFixed(1)}s`;
  const totalSeconds = Math.round(s);
  if (totalSeconds < 3_600) {
    const m = Math.floor(totalSeconds / 60);
    return `${m}m ${String(totalSeconds % 60).padStart(2, "0")}s`;
  }
  // Past an hour, seconds are noise; roll into hours and then days.
  const totalMinutes = Math.floor(totalSeconds / 60);
  const h = Math.floor(totalMinutes / 60);
  if (h < 24) return `${h}h ${String(totalMinutes % 60).padStart(2, "0")}m`;
  return `${Math.floor(h / 24)}d ${h % 24}h`;
};

/** Render a day count as the largest sensible unit: "3d", "6wk", "4mo", "5.8y". */
export const fmtDays = (days: number | null | undefined) => {
  if (days === null || days === undefined || !Number.isFinite(days) || days <= 0) return "—";
  if (days < 14) return `${Math.round(days)}d`;
  if (days < 60) return `${Math.round(days / 7)}wk`;
  if (days < 365) return `${Math.round(days / 30)}mo`;
  return `${(days / 365).toFixed(1)}y`;
};

/** Render a minute count as the largest sensible units: "45m", "3h 20m", "5d 4h". */
export const humanizeMinutes = (mins: number | null | undefined) => {
  if (mins === null || mins === undefined || !Number.isFinite(mins) || mins <= 0) return "—";
  let m = Math.round(mins);
  const d = Math.floor(m / 1440); m -= d * 1440;
  const h = Math.floor(m / 60); m -= h * 60;
  if (d >= 1) return h ? `${d}d ${h}h` : `${d}d`;
  if (h >= 1) return m ? `${h}h ${m}m` : `${h}h`;
  return `${m}m`;
};

/** Wall-clock time a trade was open, from its entry/exit ISO timestamps. */
export const fmtTradeDuration = (startIso?: string, endIso?: string) => {
  if (!startIso || !endIso) return "—";
  const a = new Date(startIso).getTime();
  const b = new Date(endIso).getTime();
  if (!Number.isFinite(a) || !Number.isFinite(b) || b < a) return "—";
  return humanizeMinutes((b - a) / 60000) || "<1m";
};

/** Compact, readable rendering of a single ISO timestamp (date, plus time when intraday). */
export const fmtTs = (iso?: string) => {
  if (!iso) return "—";
  const t = new Date(iso).getTime();
  if (!Number.isFinite(t)) return iso;
  const dt = new Date(t);
  const date = dt.toLocaleDateString(undefined, { year: "2-digit", month: "short", day: "numeric" });
  const intraday = dt.getHours() !== 0 || dt.getMinutes() !== 0;
  return intraday
    ? `${date}, ${dt.toLocaleTimeString(undefined, { hour: "2-digit", minute: "2-digit" })}`
    : date;
};

/** "Jan 3 '24 → Mar 8 '24" span between two ISO dates. */
export const fmtDateRange = (startIso?: string, endIso?: string) => {
  const one = (iso?: string) => {
    if (!iso) return null;
    const t = new Date(iso).getTime();
    if (!Number.isFinite(t)) return null;
    return new Date(t).toLocaleDateString(undefined, { year: "2-digit", month: "short", day: "numeric" });
  };
  const a = one(startIso), b = one(endIso);
  if (!a && !b) return "—";
  if (a && b) return a === b ? a : `${a} → ${b}`;
  return a || b || "—";
};

export const timeAgo = (iso: string) => {
  const then = new Date(iso).getTime();
  const s = Math.max(0, Math.floor((Date.now() - then) / 1000));
  if (s < 60) return `${s}s ago`;
  const m = Math.floor(s / 60);
  if (m < 60) return `${m}m ago`;
  const h = Math.floor(m / 60);
  if (h < 24) return `${h}h ago`;
  return `${Math.floor(h / 24)}d ago`;
};

/** "0.12 to 0.45" across a strategy's per-asset rows; one value when they agree. */
export const fmtRange = (values: number[], dp = 2) => {
  if (!values.length) return "—";
  const lo = Math.min(...values), hi = Math.max(...values);
  return lo === hi ? fmtNum(lo, dp) : `${fmtNum(lo, dp)} to ${fmtNum(hi, dp)}`;
};

export const fmtRangeInt = (values: number[]) => {
  if (!values.length) return "—";
  const lo = Math.min(...values), hi = Math.max(...values);
  return lo === hi ? fmtInt(lo) : `${fmtInt(lo)}–${fmtInt(hi)}`;
};

export const fmtRangePct = (values: number[]) => {
  if (!values.length) return "—";
  const lo = Math.min(...values), hi = Math.max(...values);
  return lo === hi ? fmtSignedPct(lo) : `${fmtSignedPct(lo)} to ${fmtSignedPct(hi)}`;
};
