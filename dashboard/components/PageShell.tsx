import type { ReactNode } from "react";

/**
 * Shared page chrome for the routed sub-pages: a title, one line saying what
 * the page shows, and optional actions. The Overview (`/`) renders the full
 * Header instead.
 */
export function PageShell({
  title,
  subtitle,
  actions,
  children,
}: {
  title: string;
  subtitle?: string;
  actions?: ReactNode;
  children: ReactNode;
}) {
  return (
    <main className="mx-auto max-w-[1400px] px-4 py-6 sm:px-6 lg:px-8 lg:py-8">
      <div className="mb-6 flex flex-wrap items-end justify-between gap-4">
        <div className="min-w-0">
          <h1 className="text-xl font-semibold tracking-tight text-ink">{title}</h1>
          {subtitle && <p className="mt-1 max-w-3xl text-sm text-ink-soft">{subtitle}</p>}
        </div>
        {actions}
      </div>
      <div className="space-y-6">{children}</div>
    </main>
  );
}
