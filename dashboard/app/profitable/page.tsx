import { PageShell } from "@/components/PageShell";
import { ProfitableStrategies } from "@/components/ProfitableStrategies";

export default function ProfitablePage() {
  return (
    <PageShell
      title="Profitable strategies"
      subtitle="Every strategy whose latest out-of-sample return is positive, whether or not it cleared the gates. Results and source links only, no generated code."
    >
      <ProfitableStrategies />
    </PageShell>
  );
}
