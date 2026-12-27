import { fmtNum } from "./format";

interface BenchmarkFields {
  oosReturnPct: number;
  marketReturnPct: number;
  oosSharpe: number;
  marketSharpe: number;
  beatsMarket: boolean;
}

/**
 * How a strategy compared with buy-and-hold of its own assets over the same
 * window. The gate passes on return, or on Sharpe when buy-and-hold's Sharpe is
 * positive, so a pass can come with a lower return. The wording says which
 * test it won instead of implying the return gap always favours the strategy.
 */
export function benchmarkVerdict(s: BenchmarkFields): { beat: boolean; short: string; text: string } {
  const gap = s.oosReturnPct - s.marketReturnPct;
  if (!s.beatsMarket) {
    return {
      beat: false,
      short: `${fmtNum(gap)} pts`,
      text: `Trailed buy-and-hold by ${fmtNum(Math.abs(gap))} pts and did not beat its Sharpe`,
    };
  }
  if (gap >= 0) {
    return {
      beat: true,
      short: `+${fmtNum(gap)} pts`,
      text: `Beat buy-and-hold by ${fmtNum(gap)} pts`,
    };
  }
  return {
    beat: true,
    short: `Sharpe ${fmtNum(s.oosSharpe)} vs ${fmtNum(s.marketSharpe)}`,
    text: `Beat buy-and-hold on Sharpe (${fmtNum(s.oosSharpe)} vs ${fmtNum(s.marketSharpe)}) while trailing its return by ${fmtNum(Math.abs(gap))} pts`,
  };
}
