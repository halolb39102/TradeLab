"use client";

import clsx from "clsx";
import {
  useEffect,
  useId,
  useLayoutEffect,
  useRef,
  useState,
  type CSSProperties,
  type ReactNode,
} from "react";
import { createPortal } from "react-dom";
import { HelpCircle } from "lucide-react";
import { fmtDuration } from "@/lib/format";
import { metricHelp } from "@/lib/metricHelp";

export function Card({
  children,
  className,
}: {
  children: ReactNode;
  className?: string;
}) {
  return <div className={clsx("card", className)}>{children}</div>;
}

export function SectionTitle({
  title,
  description,
  right,
}: {
  title: string;
  description?: ReactNode;
  right?: ReactNode;
}) {
  return (
    <div className="mb-4 flex flex-wrap items-start justify-between gap-x-4 gap-y-2">
      <div className="min-w-0">
        <h2 className="text-[15px] font-semibold leading-6 text-ink">{title}</h2>
        {description && (
          <p className="mt-0.5 max-w-3xl text-[13px] leading-5 text-ink-soft">{description}</p>
        )}
      </div>
      {right && <div className="flex shrink-0 flex-wrap items-center gap-2">{right}</div>}
    </div>
  );
}

export function Stat({
  label,
  value,
  sub,
  tone = "default",
}: {
  label: string;
  value: ReactNode;
  sub?: ReactNode;
  tone?: "default" | "ok" | "bad" | "warn";
}) {
  const toneClass = {
    default: "text-ink",
    ok: "text-ok",
    bad: "text-bad",
    warn: "text-warn",
  }[tone];
  return (
    <div className="flex min-w-0 flex-col gap-0.5">
      <MetricLabel label={label} className="text-xs text-ink-mute" />
      <div className={clsx("text-lg font-semibold leading-7", toneClass)}>{value}</div>
      {sub && <div className="text-xs text-ink-mute">{sub}</div>}
    </div>
  );
}

/** Width (px) of the floating help popup — mirrors the `w-64` Tailwind class. */
const METRIC_HELP_POPUP_WIDTH = 256;
const METRIC_HELP_GUTTER = 8;

export function MetricLabel({
  label,
  className,
}: {
  label: string;
  className?: string;
}) {
  const help = metricHelp(label);
  const reactId = useId();
  const tooltipId = `metric-help-${reactId}`;
  const triggerRef = useRef<HTMLButtonElement>(null);
  const popupRef = useRef<HTMLDivElement>(null);
  const [open, setOpen] = useState(false);
  const [mounted, setMounted] = useState(false);
  const [style, setStyle] = useState<CSSProperties>({
    position: "fixed",
    top: -9999,
    left: -9999,
    width: METRIC_HELP_POPUP_WIDTH,
  });

  // Popups render into a portal only after mount so the server-rendered
  // markup (never open) matches the first client paint.
  useEffect(() => {
    setMounted(true);
  }, []);

  useLayoutEffect(() => {
    if (!open) return;
    const trigger = triggerRef.current;
    if (!trigger) return;

    const reposition = () => {
      const rect = trigger.getBoundingClientRect();
      const popup = popupRef.current;
      const width = popup?.offsetWidth || METRIC_HELP_POPUP_WIDTH;
      const height = popup?.offsetHeight || 0;
      let left = rect.left + rect.width / 2 - width / 2;
      left = Math.max(
        METRIC_HELP_GUTTER,
        Math.min(left, window.innerWidth - width - METRIC_HELP_GUTTER)
      );
      const spaceBelow = window.innerHeight - rect.bottom;
      const flip =
        height > 0 &&
        spaceBelow < height + METRIC_HELP_GUTTER &&
        rect.top > height + METRIC_HELP_GUTTER;
      const top = flip ? rect.top - height - METRIC_HELP_GUTTER : rect.bottom + METRIC_HELP_GUTTER;
      setStyle({ position: "fixed", top, left, width });
    };

    reposition();
    window.addEventListener("scroll", reposition, true);
    window.addEventListener("resize", reposition);
    return () => {
      window.removeEventListener("scroll", reposition, true);
      window.removeEventListener("resize", reposition);
    };
  }, [open]);

  if (!help) return <span className={className}>{label}</span>;

  const show = () => setOpen(true);
  const hide = () => setOpen(false);

  return (
    <span className={clsx("inline-flex items-center gap-1", className)}>
      <span>{label}</span>
      <span className="relative">
        <button
          ref={triggerRef}
          type="button"
          aria-label={`Explain ${label}`}
          aria-describedby={tooltipId}
          className="focusable grid h-4 w-4 place-items-center rounded-full text-ink-mute/70 transition-colors hover:text-ink"
          onMouseEnter={show}
          onMouseLeave={hide}
          onFocus={show}
          onBlur={hide}
        >
          <HelpCircle className="h-3.5 w-3.5" />
        </button>
        {mounted &&
          open &&
          createPortal(
            <div
              ref={popupRef}
              id={tooltipId}
              role="tooltip"
              style={style}
              className="pointer-events-none z-[90] max-w-[calc(100vw-16px)] rounded-md bg-ink px-3 py-2.5 text-left text-xs font-normal leading-5 text-white shadow-overlay"
            >
              <strong className="mb-0.5 block font-semibold text-white">{help.title}</strong>
              <span className="text-white/80">{help.explanation}</span>
            </div>,
            document.body
          )}
      </span>
    </span>
  );
}

export function Chip({
  children,
  tone = "neutral",
  className,
}: {
  children: ReactNode;
  tone?: "ok" | "bad" | "warn" | "info" | "neutral";
  className?: string;
}) {
  const tones = {
    ok: "bg-ok-soft text-ok",
    bad: "bg-bad-soft text-bad",
    warn: "bg-warn-soft text-warn",
    info: "bg-accent-soft text-accent",
    neutral: "bg-subtle text-ink-soft",
  };
  return <span className={clsx("chip", tones[tone], className)}>{children}</span>;
}

type Severity = "normal" | "warning" | "critical";

/** Meter fill steps from the accent to warning to danger as usage nears its cap. */
function severity(ratio: number): Severity {
  if (ratio >= 1) return "critical";
  if (ratio >= 0.8) return "warning";
  return "normal";
}

const METER_FILL: Record<Severity, string> = {
  normal: "bg-viz-1",
  warning: "bg-viz-warning",
  critical: "bg-viz-critical",
};

/** The unfilled track is a light step of the fill's own hue. */
const METER_TRACK: Record<Severity, string> = {
  normal: "bg-viz-1/15",
  warning: "bg-viz-warning/25",
  critical: "bg-viz-critical/15",
};

/** Thin labeled meter against a cap. */
export function Gauge({
  value,
  max,
  label,
  unit,
}: {
  value: number;
  max: number;
  label: string;
  unit?: string;
}) {
  const ratio = value / Math.max(1, max);
  const pct = Math.max(0, Math.min(100, ratio * 100));
  const level = severity(ratio);
  return (
    <div>
      <div className="mb-1 flex items-baseline justify-between gap-2 text-xs">
        <span className="text-ink-soft">{label}</span>
        <span className="tabular-nums text-ink">
          {value.toLocaleString()}
          {unit && <span className="text-ink-mute"> {unit}</span>}
          <span className="text-ink-mute"> / {max.toLocaleString()}</span>
        </span>
      </div>
      <div className={clsx("h-1.5 w-full overflow-hidden rounded-sm", METER_TRACK[level])}>
        <div className={clsx("h-full rounded-sm", METER_FILL[level])} style={{ width: `${pct}%` }} />
      </div>
    </div>
  );
}

/**
 * Live "how close is this strategy to done" bar. Anchored to the server-supplied
 * moment the strategy started building (`startedAt`) and ticked once a second
 * against an expected total duration (`estimateMs`, e.g. the average processing
 * time per strategy). Because the backend never emits a true completion percent,
 * the fill is a time estimate: it climbs toward — but is capped just under — 100%
 * while the strategy is still running, and flips to an "over estimate" state once
 * elapsed passes the estimate. Renders nothing without a valid anchor/estimate.
 */
export function StrategyProgressBar({
  startedAt,
  estimateMs,
  label,
  caption,
}: {
  startedAt: string;
  estimateMs: number;
  label?: ReactNode;
  caption?: ReactNode;
}) {
  const startMs = Date.parse(startedAt);
  const hasAnchor = Number.isFinite(startMs) && estimateMs > 0;
  // Seed `now` to the start instant so the server-rendered markup (elapsed 0)
  // matches first client paint; the interval then advances it on the client only.
  const [now, setNow] = useState<number>(() => (hasAnchor ? startMs : 0));

  useEffect(() => {
    if (!hasAnchor) return;
    const tick = () => setNow(Date.now());
    tick();
    const id = setInterval(tick, 1_000);
    return () => clearInterval(id);
  }, [hasAnchor, startMs]);

  if (!hasAnchor) return null;

  const elapsed = Math.max(0, now - startMs);
  const rawPct = (elapsed / estimateMs) * 100;
  const overrun = rawPct >= 100;
  // Never visually claim "done" while the strategy is still being tested.
  const pct = Math.max(3, Math.min(overrun ? 100 : 96, rawPct));
  const remaining = Math.max(0, estimateMs - elapsed);
  const level: Severity = overrun ? "warning" : "normal";

  return (
    <div>
      <div className="mb-1 flex items-baseline justify-between gap-2 text-xs">
        <span className="min-w-0 truncate text-ink-soft">{label}</span>
        <span className="shrink-0 tabular-nums text-ink">
          {overrun ? (
            <span className="text-warn">over estimate · {fmtDuration(elapsed)} elapsed</span>
          ) : (
            <>about {fmtDuration(remaining)} left</>
          )}
        </span>
      </div>
      <div className={clsx("h-1.5 w-full overflow-hidden rounded-sm", METER_TRACK[level])}>
        <div
          className={clsx("h-full rounded-sm transition-[width] duration-700 ease-linear", METER_FILL[level])}
          style={{ width: `${pct}%` }}
        />
      </div>
      {caption && (
        <div className="mt-1 flex items-baseline justify-between gap-2 text-2xs text-ink-mute">
          <span className="min-w-0 truncate">{caption}</span>
          <span className="shrink-0 tabular-nums">{Math.round(Math.min(100, rawPct))}%</span>
        </div>
      )}
    </div>
  );
}

/** Tiny inline IS-vs-OOS degradation visual — the overfitting tell. */
export function DegradationBar({
  is,
  oos,
}: {
  is: number;
  oos: number;
}) {
  const max = Math.max(0.5, is, oos);
  const isW = (Math.max(0, is) / max) * 100;
  const oosW = (Math.max(0, oos) / max) * 100;
  const deg = Math.max(0, is - oos);
  const danger = deg >= 0.75;
  return (
    <div className="space-y-1.5">
      <Row label="In-sample" w={isW} val={is} cls="bg-viz-neutral" />
      <Row
        label="Out-of-sample"
        w={oosW}
        val={oos}
        cls={danger ? "bg-viz-critical" : "bg-viz-1"}
      />
      <p className="text-2xs text-ink-mute">
        Degradation {deg.toFixed(2)}{danger ? " — at or above the 0.75 limit" : " — under the 0.75 limit"}
      </p>
    </div>
  );
}

function Row({
  label,
  w,
  val,
  cls,
}: {
  label: string;
  w: number;
  val: number;
  cls: string;
}) {
  return (
    <div className="flex items-center gap-3">
      <span className="w-24 shrink-0 text-xs text-ink-mute">{label}</span>
      <div className="h-1.5 flex-1 overflow-hidden rounded-sm bg-subtle">
        <div className={clsx("h-full rounded-sm", cls)} style={{ width: `${w}%` }} />
      </div>
      <span className="w-10 shrink-0 text-right text-xs font-medium tabular-nums text-ink">
        {val.toFixed(2)}
      </span>
    </div>
  );
}
