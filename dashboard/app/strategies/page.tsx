"use client";

import { useState } from "react";
import { PageShell } from "@/components/PageShell";
import { MarketBeaters, MarketBeaterSearch } from "@/components/MarketBeaters";

export default function StrategiesPage() {
  const [query, setQuery] = useState("");
  return (
    <PageShell
      title="Accepted strategies"
      subtitle="Strategies that completed all 12 builder iterations, cleared the out-of-sample and confirmation gates, beat buy-and-hold of their assets on return or Sharpe, and traded in both bull and bear regimes."
      actions={<MarketBeaterSearch value={query} onChange={setQuery} />}
    >
      <MarketBeaters query={query} />
    </PageShell>
  );
}
