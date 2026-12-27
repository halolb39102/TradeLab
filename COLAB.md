# Google Colab Setup

Use Colab when you want the scanner, Gemini Research Agent, and Builder Agent
to run away from your laptop.

## One-Time Setup

1. Open Google Colab and create a new notebook.
2. In Colab's left sidebar, open **Secrets** and add:
   - `GEMINI_RESEARCH_AGENT_API_KEYA`
   - `GEMINI_BUILDER_AGENT_API_KEY1A`
   - `GEMINI_BUILDER_AGENT_API_KEY2A`
   - `GEMINI_BUILDER_AGENT_API_KEY3A`
   - `GEMINI_BUILDER_AGENT_API_KEY4A`
   - `GEMINI_RESEARCH_AGENT_API_KEYB`
   - `GEMINI_BUILDER_AGENT_API_KEY1B`
   - `GEMINI_BUILDER_AGENT_API_KEY2B`
   - `GEMINI_BUILDER_AGENT_API_KEY3B`
   - `GEMINI_BUILDER_AGENT_API_KEY4B`
3. Upload or open `colab_trading_research.ipynb`.
4. Set `REPO_URL` in the first notebook cell to this repo's URL (or your fork).

## Run Tonight

In the notebook, run the cells top to bottom. The important command is:

```bash
python bot.py learn \
  --symbols SPY QQQ IWM TLT GLD ES=F NQ=F BTC/USDT ETH/USDT \
  --period 7y \
  --max-pages-per-source 3 \
  --max-sources-per-cycle 2 \
  --max-docs 4 \
  --max-trials 4 \
  --assets-per-strategy 0
```

The default Gemini path runs two isolated baton workflows in parallel
(`WORKFLOW_POOL_SIZE=2`). Workflow A starts immediately; Workflow B starts
independently when `--max-docs` is at least 2. Each workflow has its own Research key plus Builder 1
(architect), Builder 2 (debugger), Builder 3 (tuner), and Builder 4 (optimizer).
Builders 2, 3, and 4 can debug, tune, and optimize bounded code edits. Gemini
writes/fixes/tunes; local sandboxed backtests evaluate across the asset batch.
The fast baton spends one normal Gemini call per agent per strategy: Research,
Builder 1, Builder 2, Builder 3, and Builder 4. The old multi-trial optimization
loop is not the default cloud path.
For smoke tests with `--max-docs 1`, the runner launches only Workflow A so it
tests exactly one strategy quickly.

The only shared state between Workflow A and Workflow B is SQLite: source
articles are claimed as `in_use` so both workflows cannot research the same
article, then marked `used` when the strategy is done.

Default Gemini model is `gemini-3.8-flash`. The runtime enforces one local
Gemini call per key per 60 seconds, with RPD counted from midnight Pacific Time,
keeping each project under 1,500 RPD. It also tracks and throttles each key's
rolling TPM against `GEMINI_MAX_TOKENS_PER_MINUTE=250000`.
Local asset backtests use `LOCAL_BACKTEST_POOL_SIZE=2` by default, which runs
independent sandbox subprocesses in parallel without adding Gemini calls.

For both lanes to stay busy, make sure the scan finds enough articles. A good
starting command is `--max-sources-per-cycle 2 --max-pages-per-source 3
--max-docs 4`, which targets up to four strategies per lane.

This does all of this in one run:

1. Scans the public source list into `research_corpus/latest.jsonl`.
2. Uses Gemini to convert source snippets into strategy handoff JSON.
3. Runs Builder 1 through Builder 4 once each, with local backtests between them.
4. Stores results in `results.db`.
5. Exports `results.xlsx`.
6. Logs live token/RPM/TPM/RPD telemetry to SQLite and the `system_telemetry`
   spreadsheet sheet, plus minimal stage average timings in `runtime_averages`.
7. Prints the shortlist.

To keep Colab running while the runtime stays alive:

```bash
python bot.py loop \
  --symbols SPY QQQ IWM TLT GLD ES=F NQ=F BTC/USDT ETH/USDT \
  --period 7y \
  --max-pages-per-source 3 \
  --max-sources-per-cycle 2 \
  --max-docs 4 \
  --max-trials 4 \
  --assets-per-strategy 0 \
  --minutes 60
```

## Keeping Results

Colab runtimes reset. Download these after a run, or mount Google Drive in the
notebook and copy them there:

- `results.db`
- `results.xlsx`
- `strategy_ideas/`
- `research_corpus/`

The project currently stops at strategy testing and selection; it does not
submit orders from Colab.
