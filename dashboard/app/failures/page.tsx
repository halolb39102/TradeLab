import { PageShell } from "@/components/PageShell";
import { FailuresFeed } from "@/components/FailuresFeed";
import { FetchFailuresFeed } from "@/components/FetchFailuresFeed";

export default function FailuresPage() {
  return (
    <PageShell
      title="Failures"
      subtitle="Build and execution errors, and article URLs the scanner could not fetch. Strategies that ran and failed a financial gate are under Rejected."
    >
      <div className="grid grid-cols-1 gap-6 xl:grid-cols-2">
        <FailuresFeed />
        <FetchFailuresFeed />
      </div>
    </PageShell>
  );
}
