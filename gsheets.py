"""Optional Google Sheets export of benchmark-beating strategies.

Workflow A and Workflow B each get their **own worksheet tab** (``Workflow A`` /
``Workflow B``) so the two parallel research loops can write concurrently without
ever touching the same rows. Within a tab there is **one row per strategy**
(keyed by strategy name + symbol):

* only strategies that cleared the final gate and beat their buy-and-hold
  benchmark over the same window are stored, and
* a row is overwritten only when a later iteration produces a strictly higher
  OOS Sharpe,

so each strategy's row always holds the single best Python code found across all
three workflow cycles.

This integration is **optional**. With no Google Sheets credentials configured,
every call is a silent no-op — exactly like the other optional cloud libraries —
so the research loop never fails because Sheets is unavailable. Configure with:

    GSHEETS_SPREADSHEET_ID=<the spreadsheet key from its URL>
    GSHEETS_CREDENTIALS_FILE=/path/to/service-account.json   # shared with the sheet

Share the target spreadsheet with the service account's client_email (Editor)
once, and both workflow tabs are created automatically on first write.
"""
from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Any

# Column order for each workflow tab. "code" holds the full best Python source.
HEADER = [
    "updated_utc",
    "strategy",
    "symbol",
    "asset_class",
    "family",
    "oos_sharpe",
    "oos_return_pct",
    "benchmark_return_pct",
    "outperformance_pct",
    "oos_max_drawdown_pct",
    "oos_win_rate_pct",
    "oos_trades",
    "oos_expectancy_pct",
    "cycle",
    "source_url",
    "source_fidelity",
    "code",
]
_STRATEGY_COL = HEADER.index("strategy")
_SYMBOL_COL = HEADER.index("symbol")
_SHARPE_COL = HEADER.index("oos_sharpe")

_lock = threading.Lock()  # gspread client is not thread-safe; serialize per process
_client: Any = None
_spreadsheet: Any = None
_worksheets: dict[str, Any] = {}
_disabled = False  # set once creds/library are confirmed missing, to stay quiet


def _spreadsheet_id() -> str:
    return (
        os.environ.get("GSHEETS_SPREADSHEET_ID")
        or os.environ.get("GOOGLE_SHEETS_SPREADSHEET_ID")
        or ""
    ).strip()


def _credentials_file() -> str:
    return (
        os.environ.get("GSHEETS_CREDENTIALS_FILE")
        or os.environ.get("GOOGLE_SHEETS_CREDENTIALS_FILE")
        or os.environ.get("GOOGLE_APPLICATION_CREDENTIALS")
        or ""
    ).strip()


def enabled() -> bool:
    """True only when a spreadsheet id, a readable creds file, and gspread exist."""
    if _disabled:
        return False
    creds = _credentials_file()
    if not _spreadsheet_id() or not creds or not Path(creds).is_file():
        return False
    try:  # cheap import probe; the heavy auth happens lazily in _get_spreadsheet
        import gspread  # noqa: F401
    except Exception:  # noqa: BLE001 - optional dependency absent
        return False
    return True


def _get_spreadsheet() -> Any:
    global _client, _spreadsheet
    if _spreadsheet is not None:
        return _spreadsheet
    import gspread

    _client = gspread.service_account(filename=_credentials_file())
    _spreadsheet = _client.open_by_key(_spreadsheet_id())
    return _spreadsheet


def _tab_name(workflow_id: str) -> str:
    wf = (workflow_id or "A").strip().upper() or "A"
    return f"Workflow {wf}"


def _get_worksheet(workflow_id: str) -> Any:
    name = _tab_name(workflow_id)
    if name in _worksheets:
        return _worksheets[name]
    import gspread

    sh = _get_spreadsheet()
    try:
        ws = sh.worksheet(name)
    except gspread.WorksheetNotFound:
        ws = sh.add_worksheet(title=name, rows=200, cols=len(HEADER))
        ws.update(values=[HEADER], range_name="A1")
    # Guarantee the header exists even on a pre-existing empty tab.
    if not ws.acell("A1").value:
        ws.update(values=[HEADER], range_name="A1")
    _worksheets[name] = ws
    return ws


def _read_code(code_path: str | None) -> str:
    if not code_path:
        return ""
    try:
        return Path(code_path).read_text(encoding="utf-8")
    except Exception:  # noqa: BLE001 - missing/unreadable archive -> store metadata only
        return ""


def _num(value: Any, default: float = 0.0) -> float:
    try:
        f = float(value)
    except (TypeError, ValueError):
        return default
    return f if f == f and f not in (float("inf"), float("-inf")) else default


def _row_values(result: dict[str, Any]) -> list[Any]:
    import datetime as _dt

    oos_return = _num(result.get("oos_return_pct"))
    # The primary benchmark: buy-and-hold of the same assets (not the S&P 500).
    benchmark = _num(result.get("market_return"))
    return [
        _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        str(result.get("name", "")),
        str(result.get("symbol", "")),
        str(result.get("asset_class", "")),
        str(result.get("family", "")),
        round(_num(result.get("oos_sharpe")), 4),
        round(oos_return, 4),
        round(benchmark, 4),
        round(oos_return - benchmark, 4),
        round(_num(result.get("oos_max_drawdown_pct")), 4),
        round(_num(result.get("oos_win_rate_pct")), 4),
        int(_num(result.get("oos_trades"))),
        round(_num(result.get("oos_expectancy_pct")), 4),
        int(_num(result.get("cycle_number"), 1)) or 1,
        str(result.get("source_url", "")),
        str(result.get("source_fidelity", "unknown")),
        _read_code(result.get("code_path")),
    ]


def upsert_winner(workflow_id: str, result: dict[str, Any]) -> bool:
    """Store/overwrite a strategy's best code in its workflow tab.

    Returns True when a row was written (appended or overwritten), False when the
    integration is disabled, the strategy did not beat its benchmark, or an existing
    row already holds equal-or-better code. Never raises into the research loop.
    """
    if not enabled():
        return False
    if (
        not result
        or not result.get("passed_alpha_gate")
        or not result.get("beats_market")
        or not result.get("code_path")
    ):
        return False
    try:
        with _lock:
            ws = _get_worksheet(workflow_id)
            new_row = _row_values(result)
            name, symbol = new_row[_STRATEGY_COL], new_row[_SYMBOL_COL]
            rows = ws.get_all_values()  # includes the header in rows[0]
            target_index: int | None = None  # 1-based sheet row
            for idx, existing in enumerate(rows[1:], start=2):
                if (
                    len(existing) > _SYMBOL_COL
                    and existing[_STRATEGY_COL] == name
                    and existing[_SYMBOL_COL] == symbol
                ):
                    target_index = idx
                    existing_sharpe = _num(existing[_SHARPE_COL]) if len(existing) > _SHARPE_COL else float("-inf")
                    if _num(new_row[_SHARPE_COL]) <= existing_sharpe:
                        return False  # current row already holds equal-or-better code
                    break
            if target_index is None:
                ws.append_row(new_row, value_input_option="RAW")
            else:
                end_col = chr(ord("A") + len(HEADER) - 1)
                ws.update(
                    values=[new_row],
                    range_name=f"A{target_index}:{end_col}{target_index}",
                    value_input_option="RAW",
                )
            return True
    except Exception as exc:  # noqa: BLE001 - Sheets/network failure must not stop research
        global _disabled
        # Auth/permission errors will keep failing; quiet down after first surface.
        msg = str(exc).lower()
        if any(s in msg for s in ("permission", "denied", "invalid_grant", "not found", "401", "403")):
            _disabled = True
        print(f"[gsheets] skipped winner export for {result.get('name', '?')}: {type(exc).__name__}: {exc}")
        return False
