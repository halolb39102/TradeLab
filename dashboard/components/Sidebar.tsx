"use client";

import {
  AlertTriangle,
  BookOpenText,
  GitBranch,
  Home,
  LayoutGrid,
  Menu,
  Trophy,
  TrendingUp,
  X,
  XCircle,
  Gauge as GaugeIcon,
} from "lucide-react";
import clsx from "clsx";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, useState } from "react";
import { useRuntime } from "./RuntimeProvider";
import { timeAgo } from "@/lib/format";

const NAV = [
  { label: "Overview", icon: Home, href: "/" },
  { label: "Pipeline", icon: GitBranch, href: "/pipeline" },
  { label: "Article cache", icon: BookOpenText, href: "/cache" },
  { label: "Strategies", icon: Trophy, href: "/strategies" },
  { label: "Profitable", icon: TrendingUp, href: "/profitable" },
  { label: "Rejected", icon: XCircle, href: "/rejected" },
  { label: "Telemetry", icon: GaugeIcon, href: "/telemetry" },
  { label: "Failures", icon: AlertTriangle, href: "/failures" },
  { label: "Architecture", icon: LayoutGrid, href: "/architecture" },
];

export function Sidebar() {
  const pathname = usePathname();
  const [mobileOpen, setMobileOpen] = useState(false);

  useEffect(() => setMobileOpen(false), [pathname]);

  useEffect(() => {
    if (!mobileOpen) return;
    const previousOverflow = document.body.style.overflow;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") setMobileOpen(false);
    };
    document.body.style.overflow = "hidden";
    window.addEventListener("keydown", onKeyDown);
    return () => {
      document.body.style.overflow = previousOverflow;
      window.removeEventListener("keydown", onKeyDown);
    };
  }, [mobileOpen]);

  return (
    <>
      <header className="fixed inset-x-0 top-0 z-50 flex h-14 items-center justify-between border-b border-line bg-surface px-4 lg:hidden">
        <Link href="/" className="focusable rounded" aria-label="TradeLab overview">
          <Wordmark />
        </Link>
        <button
          type="button"
          onClick={() => setMobileOpen(true)}
          className="focusable grid h-10 w-10 place-items-center rounded-md border border-line text-ink"
          aria-label="Open navigation"
          aria-expanded={mobileOpen}
          aria-controls="mobile-navigation"
        >
          <Menu className="h-5 w-5" />
        </button>
      </header>

      {mobileOpen && (
        <div className="fixed inset-0 z-[60] lg:hidden">
          <button
            type="button"
            className="absolute inset-0 bg-ink/30"
            onClick={() => setMobileOpen(false)}
            aria-label="Close navigation"
          />
          <aside
            id="mobile-navigation"
            className="absolute inset-y-0 right-0 flex w-[min(88vw,20rem)] flex-col border-l border-line bg-surface px-3 py-4 shadow-overlay"
            aria-label="Mobile navigation"
          >
            <div className="flex items-center justify-between px-2.5">
              <Wordmark />
              <button
                type="button"
                onClick={() => setMobileOpen(false)}
                className="focusable grid h-10 w-10 place-items-center rounded-md border border-line text-ink-soft"
                aria-label="Close navigation"
                autoFocus
              >
                <X className="h-5 w-5" />
              </button>
            </div>
            <NavLinks pathname={pathname} className="mt-5 min-h-0 flex-1 overflow-y-auto pb-3" tall />
            <BackendStatus />
          </aside>
        </div>
      )}

      <aside className="sticky top-0 hidden h-screen w-56 shrink-0 flex-col border-r border-line bg-surface px-3 py-5 lg:flex">
        <Link href="/" className="focusable rounded px-2.5" aria-label="TradeLab overview">
          <Wordmark />
        </Link>
        <NavLinks pathname={pathname} className="mt-6 flex-1" />
        <BackendStatus />
      </aside>
    </>
  );
}

function Wordmark() {
  return (
    <div className="leading-tight">
      <div className="text-[15px] font-semibold tracking-tight text-ink">TradeLab</div>
      <div className="text-xs text-ink-mute">Strategy research</div>
    </div>
  );
}

function NavLinks({ pathname, className, tall = false }: { pathname: string; className?: string; tall?: boolean }) {
  return (
    <nav className={clsx("flex flex-col gap-0.5", className)}>
      {NAV.map(({ label, icon: Icon, href }) => {
        const active = href === "/" ? pathname === "/" : pathname.startsWith(href);
        return (
          <Link
            key={label}
            href={href}
            className={clsx("nav-item", tall && "min-h-11", active && "nav-item-active")}
            aria-current={active ? "page" : undefined}
          >
            <Icon className={clsx("h-4 w-4 shrink-0", active ? "text-ink" : "text-ink-mute")} />
            {label}
          </Link>
        );
      })}
    </nav>
  );
}

/** The one persistent backend indicator: state, newest heartbeat, database. */
function BackendStatus() {
  const runtime = useRuntime();
  const terminating = runtime.termination.state === "requested" || runtime.termination.state === "draining";
  const live = runtime.processes.filter((process) => process.active);
  const heartbeat = live.map((process) => process.heartbeatAt).sort().at(-1);
  const label = terminating ? "Shutting down" : runtime.active ? "Backend running" : "Backend idle";
  return (
    <div className="mt-4 border-t border-line px-2.5 pt-4 text-xs">
      <div className="flex items-center gap-2 text-[13px] font-medium text-ink">
        <span
          className={clsx(
            "h-2 w-2 shrink-0 rounded-full",
            terminating ? "bg-viz-warning" : runtime.active ? "bg-ok" : "border border-ink-mute",
          )}
          aria-hidden
        />
        {label}
      </div>
      <div className="mt-1 space-y-0.5 pl-4 text-ink-mute">
        {runtime.active && heartbeat ? (
          <div>
            {live.length} {live.length === 1 ? "process" : "processes"} · heartbeat {timeAgo(heartbeat)}
          </div>
        ) : null}
        <div>{runtime.databaseAvailable ? "results.db connected" : "No database found"}</div>
      </div>
    </div>
  );
}
