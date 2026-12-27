import { PageShell } from "@/components/PageShell";
import { Card, SectionTitle } from "@/components/ui";

const stages = [
  { title: "Research cache", text: "Two independent workflows claim unique public articles. The Research Agent turns each article into one mechanical specification." },
  { title: "Builder iterations", text: "Builders 1 to 4 (architect, debugger, tuner, optimizer) run for up to three cycles, 12 iterations. Gate 1 is checked after iteration 4 and the alpha gate after iteration 8; failing either ends the build." },
  { title: "Purged batch tests", text: "Each candidate runs in the sandbox on every asset of its batch, over chronological in-sample, out-of-sample and holdout windows separated by the strategy's longest holding period." },
  { title: "Out-of-sample gates", text: "A change is kept only if out-of-sample Sharpe improves. Final selection needs positive return, risk and trade-count floors, a win over buy-and-hold of the same assets, and trades in both bull and bear regimes." },
  { title: "Finalist robustness", text: "Walk-forward folds, parameter-neighborhood stability, cost and delay stress, effective-trial DSR, PBO and 10,000-path Monte Carlo run before the holdout." },
  { title: "Global lockbox", text: "A frozen finalist that clears everything above runs once on the newest six months, which nothing earlier has read. Failing it blocks approval." },
];

const contracts = [
  { title: "Asset batch", lines: ["One declared asset class per batch", "The same code runs on every asset", "Return and Sharpe are batch means", "Win rate is trade-weighted", "The 30-trade floor counts the whole batch"] },
  { title: "Data split", lines: ["Six-month global lockbox removed first", "50% in-sample / 30% out-of-sample / 20% holdout", "Holding-period purge at each boundary", "Warmup bars before every scored window", "Lockbox replayed last, once"] },
  { title: "Persistence", lines: ["All evidence goes to SQLite and the spreadsheet", "Purge and lockbox boundaries are recorded", "Legacy rows show as not evaluated", "Every trade stores its bull or bear regime", "A lockbox failure blocks approval"] },
];

export default function ArchitecturePage() {
  return (
    <PageShell
      title="Architecture"
      subtitle="How an article becomes a tested strategy: discovery, code generation, batch evaluation, gates and storage."
    >
      <Card className="p-5 sm:p-6">
        <SectionTitle
          title="From article to accepted strategy"
          description="Two workflows run this sequence in parallel; each strategy passes through it once."
        />
        <ol className="grid gap-x-8 gap-y-5 md:grid-cols-2 xl:grid-cols-3">
          {stages.map(({ title, text }, index) => (
            <li key={title} className="flex gap-3">
              <span className="w-5 shrink-0 pt-px font-mono text-[13px] text-ink-mute">{index + 1}</span>
              <div className="min-w-0">
                <h3 className="text-sm font-semibold text-ink">{title}</h3>
                <p className="mt-1 text-[13px] leading-5 text-ink-soft">{text}</p>
              </div>
            </li>
          ))}
        </ol>
      </Card>

      <div className="grid gap-4 lg:grid-cols-3">
        {contracts.map(({ title, lines }) => (
          <Card key={title} className="p-5">
            <h2 className="text-[15px] font-semibold text-ink">{title}</h2>
            <ul className="mt-3 list-disc space-y-1.5 pl-4 text-[13px] leading-5 text-ink-soft marker:text-ink-mute">
              {lines.map((line) => <li key={line}>{line}</li>)}
            </ul>
          </Card>
        ))}
      </div>
    </PageShell>
  );
}
