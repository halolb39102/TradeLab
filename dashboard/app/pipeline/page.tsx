import { PageShell } from "@/components/PageShell";
import { PipelineBoard } from "@/components/PipelineBoard";
import { TerminationBanner } from "@/components/TerminationBanner";

export default function PipelinePage() {
  return (
    <PageShell
      title="Pipeline"
      subtitle="Backend processes and where each workflow is in the research and builder sequence."
    >
      <TerminationBanner />
      <PipelineBoard />
    </PageShell>
  );
}
