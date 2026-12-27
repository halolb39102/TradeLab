// Ordinary OOS filter thresholds mirrored from builder_agent.py. The trade floor
// judges a batch's TOTAL OOS trades (runs.oos_total_trades); runs.oos_trades is
// the per-asset average and is display-only.
export const GATE = {
  minOosTrades: 30,
  maxDegradation: 0.75,
  // OOS Sharpe floor for the acceptance gate. Mirrors the backend
  // (builder_agent.MIN_OOS_SHARPE / selection.pick_best default = 0.5); the
  // dashboard must not display a stricter bar than the runtime actually applies.
  minOosSharpe: 0.5,
};
