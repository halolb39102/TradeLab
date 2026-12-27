"""
risk.py
=======
Hardcoded risk controls that OVERRIDE the model. The classifier only ever
proposes a direction/confidence; this module decides *whether* and *how large*
a trade may be, and forcibly flattens or halts trading when limits are breached.

Controls implemented:
  1. ATR-based position sizing with a hard cap of `max_risk_per_trade` (1.5%)
     of current equity at risk per trade.
  2. Algorithmic trailing stop (ratchets up, never down).
  3. Daily drawdown circuit breaker: once realized losses for a calendar day
     exceed `daily_drawdown_limit` (3%) of that day's starting equity, all new
     entries are blocked for the rest of the day.
  4. An absolute leverage / exposure cap so position sizing can never demand
     more than `max_position_pct` of equity in notional.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np


@dataclass
class RiskConfig:
    # --- sizing ---
    max_risk_per_trade: float = 0.015     # 1.5% of equity risked per trade (hard cap)
    atr_stop_mult: float = 1.5            # initial stop = entry - 1.5 * ATR
    reward_risk: float = 2.0              # take-profit distance = RR * stop distance
    max_position_pct: float = 1.0         # notional/margin cap (1.0 = no leverage)

    # --- trailing stop ---
    trail_atr_mult: float = 2.0           # trail this many ATRs behind the high
    use_trailing_stop: bool = True

    # --- circuit breaker ---
    daily_drawdown_limit: float = 0.03    # halt new entries after -3% on the day

    # --- frictions (see strategy.py) ---
    # Cash instruments (stocks/ETFs/crypto) are billed as a *percentage* of
    # notional. Futures are billed as a flat *dollar* amount per fill, so they
    # use `commission_per_trade` instead (set on a per-evaluation basis).
    taker_fee: float = 0.0004             # 4 bps taker  (cash instruments)
    maker_fee: float = 0.0002             # 2 bps maker  (cash instruments)
    slippage_bps: float = 2.0             # 2 bps slippage per fill
    commission_per_trade: float = 5.0     # $/contract/fill, used for futures only


@dataclass
class Instrument:
    """
    Describes how a backtested symbol is sized, billed, and marked.

    Cash instruments (the default) keep the original behaviour: size in
    fractional shares, pay the full notional in cash, charge percentage fees.

    Futures set `is_futures=True` and a `point_value`/`margin`: size in WHOLE
    contracts, reserve `margin` per contract (no full-notional cash outlay),
    P&L scales by `point_value`, and each fill costs `commission_per_trade`.
    """
    point_value: float = 1.0      # USD P&L per 1.00 price move, per unit
    margin: float = 0.0           # USD margin per contract; 0 => full-notional cash
    is_futures: bool = False

    @classmethod
    def cash(cls) -> "Instrument":
        return cls(point_value=1.0, margin=0.0, is_futures=False)

    @classmethod
    def from_spec(cls, spec: dict) -> "Instrument":
        """Build a futures Instrument from a CONTRACT_SPECS entry."""
        return cls(
            point_value=float(spec["point_value"]),
            margin=float(spec.get("margin", 0.0)),
            is_futures=True,
        )


def position_size(equity: float, entry_price: float, stop_distance: float,
                  cfg: RiskConfig) -> float:
    """
    Number of shares/units such that a stop-out loses at most
    `max_risk_per_trade` of equity, then clamped by the notional cap.

    This is the fix for the original bug where the code risked
    `stop_distance / price` (the raw ATR%) of equity -- which could be 2-4%+,
    not the intended 1.5%.
    """
    if stop_distance <= 0 or entry_price <= 0 or equity <= 0:
        return 0.0
    risk_budget = equity * cfg.max_risk_per_trade
    qty = risk_budget / stop_distance
    # Enforce the notional/leverage cap.
    max_qty_by_notional = (equity * cfg.max_position_pct) / entry_price
    return float(min(qty, max_qty_by_notional))


def position_size_contracts(equity: float, stop_distance: float,
                            point_value: float, margin: float,
                            cfg: RiskConfig) -> int:
    """
    Whole number of futures contracts to trade.

    Same 1.5%-of-equity risk cap as `position_size`, but a contract's dollar
    risk is `stop_distance * point_value` (NOT `stop_distance` alone -- ignoring
    the point value is the classic way futures position sizing blows up). The
    result is floored to an integer and clamped so total initial margin never
    exceeds `max_position_pct` of equity.
    """
    if stop_distance <= 0 or point_value <= 0 or equity <= 0:
        return 0
    risk_per_contract = stop_distance * point_value
    qty = (equity * cfg.max_risk_per_trade) / risk_per_contract
    if margin and margin > 0:
        max_qty_by_margin = (equity * cfg.max_position_pct) / margin
        qty = min(qty, max_qty_by_margin)
    return int(np.floor(qty))


def update_trailing_stop(current_stop: float, bar_high: float, atr_at_entry: float,
                         cfg: RiskConfig) -> float:
    """Ratchet the stop up to (running high - trail_atr_mult * ATR). Never lowers."""
    if not cfg.use_trailing_stop:
        return current_stop
    candidate = bar_high - cfg.trail_atr_mult * atr_at_entry
    return max(current_stop, candidate)


class DailyCircuitBreaker:
    """
    Tracks realized P&L per calendar day and halts new entries once the day's
    loss exceeds the configured fraction of the day's starting equity.
    """

    def __init__(self, cfg: RiskConfig):
        self.cfg = cfg
        self._day: date | None = None
        self._day_start_equity: float = 0.0
        self._day_realized_pnl: float = 0.0
        self.trips: int = 0  # how many days the breaker fired (for diagnostics)
        self._tripped_today: bool = False

    def _roll_day(self, ts, equity: float) -> None:
        d = ts.date() if hasattr(ts, "date") else ts
        if d != self._day:
            self._day = d
            self._day_start_equity = equity
            self._day_realized_pnl = 0.0
            self._tripped_today = False

    def register_pnl(self, ts, equity_before: float, pnl: float) -> None:
        self._roll_day(ts, equity_before)
        self._day_realized_pnl += pnl

    def can_trade(self, ts, equity: float) -> bool:
        """True if new entries are still allowed for this day."""
        self._roll_day(ts, equity)
        if self._day_start_equity <= 0:
            return True
        loss_frac = -self._day_realized_pnl / self._day_start_equity
        tripped = loss_frac >= self.cfg.daily_drawdown_limit
        if tripped and not self._tripped_today:
            self.trips += 1
            self._tripped_today = True
        return not tripped
