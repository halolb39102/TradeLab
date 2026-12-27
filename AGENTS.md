# Project: Self-Improving Trading-Strategy Research System

## What This Runtime Does

The runtime scans public trading research sources, uses Gemini to extract
mechanical strategy specs, builds bounded strategy-template candidates, tests
them on IS/OOS/final-holdout splits, logs every tweak attempt, exports rich
spreadsheets, and rotates to the next strategy.

## Hard Rules

- Runtime LLM is Gemini only. Do not add non-Gemini models (local or hosted) to any model chain.
- Fitness signal is out-of-sample performance, not in-sample performance.
- Data split is in-sample / out-of-sample / holdout. Holdout is for confirmation and reporting.
- Accept a tweak only when OOS improves, degradation stays small, and OOS trades are sufficient.
- Never chase win rate alone. Rank survivors by OOS return, win rate, Sharpe, and risk gates.
- Log every strategy attempt and every bounded parameter tweak to SQLite and `results.xlsx`.
- Classify results by `asset_class` so ETFs, stocks, futures, and crypto can be compared separately.
- Keep API keys in `.env`; never print or commit secrets.

## Safety Position

This implementation intentionally avoids executing arbitrary LLM-written code
in the indefinite cloud loop. The self-building loop is bounded to audited
strategy templates and parameter tweaks. If arbitrary LLM codegen is added
later, it must run only in a subprocess/container sandbox with CPU, memory,
import, network, and file-system limits plus an escape test.

## Main Commands

```bash
python bot.py doctor --online
python bot.py learn --symbols SPY QQQ IWM TLT GLD ES=F NQ=F BTC/USDT ETH/USDT --period 7y --max-pages-per-source 2 --max-sources-per-cycle 1 --max-docs 1 --max-trials 20 --assets-per-strategy 0
python bot.py loop --model gemini-3.8-flash --symbols SPY QQQ IWM TLT GLD ES=F NQ=F BTC/USDT ETH/USDT --period 7y --max-pages-per-source 2 --max-sources-per-cycle 1 --max-docs 1 --max-trials 20 --assets-per-strategy 0 --minutes 60
python bot.py select --limit 20
```
