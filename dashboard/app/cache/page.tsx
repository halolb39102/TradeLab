import { PageShell } from "@/components/PageShell";
import { ArticleCache } from "@/components/PipelineBoard";

export default function CachePage() {
  return (
    <PageShell
      title="Article cache"
      subtitle="The articles each workflow has claimed. One article becomes one strategy, which is built once."
    >
      <ArticleCache />
    </PageShell>
  );
}
