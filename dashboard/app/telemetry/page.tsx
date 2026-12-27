import { PageShell } from "@/components/PageShell";
import { TelemetryPanel } from "@/components/TelemetryPanel";

export default function TelemetryPage() {
  return (
    <PageShell
      title="Telemetry"
      subtitle="Gemini request and token budgets per key and model, Tavily search usage, and build times per strategy."
    >
      <TelemetryPanel />
    </PageShell>
  );
}
