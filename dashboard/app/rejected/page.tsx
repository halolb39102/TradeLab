import { PageShell } from "@/components/PageShell";
import { RejectedStrategies } from "@/components/RejectedStrategies";

export default function RejectedPage() {
  return (
    <PageShell
      title="Rejected strategies"
      subtitle="Strategies that ran to completion and failed a financial gate. Code and pipeline errors are listed under Failures."
    >
      <RejectedStrategies />
    </PageShell>
  );
}
