type HelpEntry = { match: RegExp; title: string; explanation: string };

const HELP: HelpEntry[] = [
  {
    match: /underlying benchmark|asset buy.?and.?hold|benchmark return/i,
    title: "Asset buy-and-hold benchmark",
    explanation: "The return from simply holding the same tested asset or asset batch over the identical OOS window. It checks whether the strategy added value beyond owning its underlying market. SPY is shown separately as a broad US-market reference.",
  },
  {
    match: /\bspy\b/i,
    title: "SPY comparison",
    explanation: "SPY tracks the S&P 500. Its return is a broad US-equity reference over the same dates; it can provide context even when the strategy trades crypto, futures, bonds, or another asset.",
  },
  {
    match: /oos|out.?of.?sample/i,
    title: "Out-of-sample (OOS)",
    explanation: "Performance on data that was not used to choose the strategy parameters. OOS evidence is the primary fitness signal because it better estimates how the rules may generalize.",
  },
  {
    match: /sharpe/i,
    title: "Sharpe ratio",
    explanation: "Annualized return per unit of total return volatility. Higher is better; near zero means little reward for the variability taken. It does not distinguish upside from downside volatility.",
  },
  {
    match: /sortino/i,
    title: "Sortino ratio",
    explanation: "Return per unit of downside volatility. Higher is better. Unlike Sharpe, it does not penalize unusually strong positive returns.",
  },
  {
    match: /calmar/i,
    title: "Calmar ratio",
    explanation: "Annualized return divided by the magnitude of maximum drawdown. Higher values indicate more return for the worst observed peak-to-trough loss.",
  },
  {
    match: /drawdown|\bdd\b/i,
    title: "Drawdown",
    explanation: "The percentage decline from the strategy’s previous equity peak. A value of −12.00% means equity fell 12% from its prior high before recovering or falling further.",
  },
  {
    match: /cvar/i,
    title: "CVaR 95%",
    explanation: "The average loss among the worst 5% of measured periods. More negative values indicate heavier downside-tail risk.",
  },
  {
    match: /\bvar\b/i,
    title: "Value at Risk",
    explanation: "A loss threshold exceeded in roughly 5% of periods at 95% confidence. It describes a cutoff, not the average loss beyond that cutoff.",
  },
  {
    match: /ulcer/i,
    title: "Ulcer index",
    explanation: "A downside-risk score based on both the depth and duration of drawdowns. Lower is better.",
  },
  {
    match: /profit factor/i,
    title: "Profit factor",
    explanation: "Gross profit divided by gross loss. Above 1.00 means winning trades produced more money than losing trades lost.",
  },
  {
    match: /expectancy/i,
    title: "Trade expectancy",
    explanation: "The average expected return per completed trade after winners and losers are combined. Positive expectancy is required by the Alpha Gate.",
  },
  {
    match: /win rate/i,
    title: "Win rate",
    explanation: "The percentage of closed trades that were profitable. It is not sufficient alone: a high win rate can still lose money when losses are much larger than gains.",
  },
  {
    match: /\bcagr\b/i,
    title: "Compound annual growth rate",
    explanation: "The constant annualized growth rate that connects starting and ending equity. It smooths the path and does not show interim risk.",
  },
  {
    match: /information ratio/i,
    title: "Information ratio",
    explanation: "Active return over the comparison benchmark divided by tracking error. Higher means benchmark outperformance was more consistent.",
  },
  {
    match: /exposure/i,
    title: "Market exposure",
    explanation: "The share of evaluated time that capital was in an open position. Lower exposure can mean more time held in cash.",
  },
  {
    match: /degradation|decay/i,
    title: "IS→OOS degradation",
    explanation: "How much performance weakened from training data to unseen OOS data. Large degradation is a warning sign for overfitting.",
  },
  {
    match: /lockbox/i,
    title: "Global lockbox",
    explanation: "A final untouched date range evaluated once with frozen parameters. It confirms the strategy after optimization and ordinary holdout checks are complete.",
  },
  {
    match: /return|p&l|profit/i,
    title: "Return",
    explanation: "Percentage change over the displayed evaluation window. +5.00% means a $100 starting value ended at $105 before considering any assumptions not included by the backtest.",
  },
  {
    match: /equity/i,
    title: "Equity",
    explanation: "The marked value of the strategy account: starting capital plus realized and unrealized profit or loss.",
  },
];

export function metricHelp(label: string): { title: string; explanation: string } | null {
  return HELP.find((entry) => entry.match.test(label)) ?? null;
}
