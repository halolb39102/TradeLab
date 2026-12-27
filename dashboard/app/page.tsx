import { Header } from "@/components/Header";
import { PipelineBoard } from "@/components/PipelineBoard";
import { ProcessingWindows } from "@/components/ProcessingWindows";
import { GateFunnel } from "@/components/GateFunnel";
import { MarketBeaters } from "@/components/MarketBeaters";
import { TerminationBanner } from "@/components/TerminationBanner";

/**
 * Overview — the command center. Only the highest-signal views: KPI header,
 * live runtime/pipeline status, and the accepted strategies. Cache, rejected
 * strategies, telemetry, and failure feeds each have their own routed page.
 */
export default function Page() {
  return (
    <main className="mx-auto max-w-[1400px] px-4 py-6 sm:px-6 lg:px-8 lg:py-8">
      <Header />
      <TerminationBanner />

      <div className="space-y-6">
        <ProcessingWindows />
        <GateFunnel />
        <PipelineBoard />
        <MarketBeaters />
      </div>

      <footer className="mt-10 border-t border-line pt-4 text-xs text-ink-mute">
        Research software. It never places orders, and nothing here is financial advice.
      </footer>
    </main>
  );
}
