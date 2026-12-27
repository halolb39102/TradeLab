// Shared shapes between the read-only API routes and dashboard clients.

export type DataSource = "database" | "none";

export interface BackendProcess {
  id: string;
  pid: number;
  hostname: string;
  command: string;
  workflowId: string;
  stage: string;
  detail: string;
  status: string;
  active: boolean;
  startedAt: string;
  heartbeatAt: string;
}

export interface WorkflowLane {
  processId: string;
  workflowId: string;
  stage: string;
  builderNumber: number;
  detail: string;
  status: string;
  active: boolean;
  startedAt: string;
  updatedAt: string;
}

export interface CachedStrategy {
  batchId: string;
  batchStatus: string;
  position: number;
  workflowId: string;
  strategyName: string;
  assetClass: string;
  articleTitle: string;
  articleUrl: string;
  status: string;
  /** ISO timestamp the builder marked this strategy `building` (empty if not yet started). */
  startedAt: string;
}

export interface LiveMetricSummary {
  return_pct?: number;
  sharpe?: number;
  sortino?: number;
  max_drawdown_pct?: number;
  win_rate_pct?: number;
  num_trades?: number;
  expectancy_pct?: number;
  market_return_pct?: number;
  beats_market?: boolean;
  bull_trades?: number;
  bear_trades?: number;
  bull_return_pct?: number;
  bear_return_pct?: number;
}

export interface WorkflowLiveSnapshot {
  workflowId: string;
  processId: string;
  updatedAt: string;
  strategyId: string;
  strategyName: string;
  sourceTitle: string;
  sourceUrl: string;
  stage: string;
  status: string;
  iteration: number;
  cycleNumber: number;
  builderNumber: number;
  builderRole: string;
  hypothesis: string;
  latestAccepted: boolean | null;
  latestError: string;
  codeHash: string;
  codeChars: number;
  latestCode: string;
  latestCodeTruncated: boolean;
  codeVisible: boolean;
  metrics: { is?: LiveMetricSummary; oos?: LiveMetricSummary };
  equity: {
    label?: string;
    symbol?: string;
    points?: { ts: string; returnPct: number }[];
  };
  history: {
    iteration?: number;
    cycle_number?: number;
    builder_role?: string;
    hypothesis?: string;
    accepted?: boolean;
    test_reused?: boolean;
    is_return_pct?: number | null;
    is_sharpe?: number | null;
    oos_return_pct?: number | null;
    oos_sharpe?: number | null;
    oos_max_drawdown_pct?: number | null;
    oos_win_rate_pct?: number | null;
    oos_trades?: number | null;
    oos_expectancy_pct?: number | null;
    market_return?: number | null;
    beats_market?: boolean;
    gate_name?: string;
    termination_reason?: string;
    error?: string;
  }[];
  monteCarlo: {
    probabilityLoss?: number | null;
    probabilityDrawdown25?: number | null;
    probabilityRuin50?: number | null;
    returnHistogram?: { left: number; right: number; count: number }[];
    drawdownHistogram?: { left: number; right: number; count: number }[];
  };
  robustness: {
    analysisStatus?: string;
    passed?: boolean | null;
    checks?: { name?: string; passed?: boolean; detail?: string }[];
    walkForward?: Record<string, unknown>;
    stressTests?: Record<string, Record<string, number | boolean> | number | string>;
  };
}

export type TerminationState = "idle" | "requested" | "draining" | "completed";

export interface Termination {
  state: TerminationState;
  detail: string;
  requestedAt: string;
  updatedAt: string;
}

export interface RuntimeStatus {
  source: DataSource;
  generatedAt: string;
  databaseAvailable: boolean;
  active: boolean;
  staleAfterSeconds: number;
  processes: BackendProcess[];
  workflows: WorkflowLane[];
  sources: { scanned: number; inUse: number; used: number };
  cache: {
    queued: number;
    building: number;
    completed: number;
    entries: CachedStrategy[];
    /** Every strategy currently `building`, across all batches (the capped
     * `entries` list can omit them when a newer batch is already queued). */
    buildingEntries: CachedStrategy[];
  };
  liveSnapshots: WorkflowLiveSnapshot[];
  termination: Termination;
}

export interface GateStep {
  /** 1-based step number in the pipeline. */
  n: number;
  /** Short, concise description of what a strategy must do to clear this step. */
  desc: string;
  /** How many of the latest strategies have cleared this step (and all before it). */
  passed: number;
  /** Which named gate (1 Viability, 2 Alpha, 3 Confirmation) owns this step. */
  gate: 1 | 2 | 3;
  /** Plain-language explanation of what this check measures and why it exists. */
  what: string;
  /** The exact bar a run must clear, stated numerically. */
  threshold: string;
  /**
   * Where the count comes from. "column" = a stored metric on the run row;
   * "analysis" = derived from the finalist robustness analysis JSON, so it is
   * only measured for runs that reached the confirmation stage.
   */
  source: "column" | "analysis";
}

export interface Overview {
  source: DataSource;
  generatedAt: string;
  strategiesEvaluated: number;
  /** Gate 1 — cleared the viability gate and ran the optimization cycles. */
  passedViabilityGate: number;
  /** Gate 2 — cleared the Alpha Gate: positive OOS return, Sharpe floor, beats
   * its benchmark, and exercised both Bull and Bear regimes (before the final
   * lockbox/robustness confirmation). */
  passedAlphaGate: number;
  /** Final gate — OOS survivors (market-beating strategies). */
  passedGate: number;
  rejectedGate: number;
  /** Cumulative count of latest strategies clearing each gate, in pipeline order. */
  gateFunnel: GateStep[];
  rejectionRate: number;
  bestOosSharpe: number;
  bestOosReturnPct: number;
  symbolsCovered: number;
  builderIterations: number;
  failedStrategies: number;
  tokensSpent: number;
  fullyProcessed: {
    minutes15: number;
    minutes30: number;
    hour1: number;
    hours24: number;
    week1: number;
    month1: number;
    year1: number;
    ytd: number;
  };
  gate: {
    minOosTrades: number;
    maxDegradation: number;
    minOosSharpe: number;
  };
  champion: StrategySummary | null;
}

export interface StrategySummary {
  id: string;
  strategyId: string | null;
  name: string;
  family: string;
  template: string;
  symbol: string;
  assetClass: string;
  assetBatch: string[];
  batchSize: number;
  dataProvider: string;
  timeframe: string;
  /** Article-declared trade-holding period in calendar days, driving the lookback below. */
  holdingPeriodDays: number | null;
  /** Whether holdingPeriodDays came from the source article or a template default. */
  holdingPeriodSource: "source" | "signal" | "";
  /** Calendar days of history actually pulled for this backtest. */
  lookbackDays: number | null;
  /** Exact common market-data span persisted by new backtests; blank on legacy rows. */
  backtestStart: string;
  backtestEnd: string;
  ts: string;
  sourceUrl: string;
  sourceTitle: string;
  decision: "keep" | "discard";
  passesFilters: boolean;
  isSharpe: number;
  oosSharpe: number;
  isReturnPct: number;
  isTrades: number;
  oosReturnPct: number;
  oosMaxDrawdownPct: number;
  oosWinRatePct: number;
  /** Per-asset average OOS trades (display). */
  oosTrades: number;
  /** Total OOS trades across the batch -- what the trade floor judges. */
  oosTotalTrades: number;
  oosExpectancyPct: number;
  holdoutSharpe: number;
  holdoutReturnPct: number;
  holdoutTrades: number;
  purgeBars: number;
  globalLockboxStatus: string;
  globalLockboxStart: string;
  globalLockboxEnd: string;
  globalLockboxPass: boolean | null;
  globalLockboxSharpe: number;
  globalLockboxReturnPct: number;
  globalLockboxMaxDrawdownPct: number;
  globalLockboxTrades: number;
  marketReturnPct: number;
  /** Buy-and-hold Sharpe over the same window; the benchmark gate also passes
   * a strategy that beats it on Sharpe while trailing on return. */
  marketSharpe: number;
  beatsMarket: boolean;
  passedAlphaGate: boolean;
  completedIterations: number;
  cycleNumber: number;
  earlyStopReason: string;
  degradation: number;
  score: number;
  bestAttemptOosSharpe: number | null;
  worstAttemptOosSharpe: number | null;
  bestAttemptIteration: number | null;
  worstAttemptIteration: number | null;
  analysisStatus: "complete" | "unavailable" | "not_evaluated" | "off";
  robustnessMode: "off" | "shadow" | "enforce";
  robustnessPass: boolean | null;
  approvalStatus: string;
  primaryBenchmarkReturnPct: number;
  spyReturnPct: number;
  oosSortino: number;
  oosCagrPct: number;
  oosCalmar: number;
  oosProfitFactor: number;
  oosVar95Pct: number;
  oosCvar95Pct: number;
  oosUlcerIndex: number;
  psr: number;
  dsr: number;
  pbo: number | null;
  oosBullTrades: number;
  oosBearTrades: number;
  oosUnknownMoodTrades: number;
  oosBullPnl: number;
  oosBearPnl: number;
  oosBullReturnPct: number;
  oosBearReturnPct: number;
  oosBullBearProfitable: boolean;
  rejectReason?: string | null;
  /** Designed financial test that rejected an otherwise completed backtest. */
  rejectionGate?: string | null;
  rejectionGateLabel?: string | null;
}

export interface BuilderIteration {
  id: number;
  strategyId: string | null;
  iteration: number;
  role: string;
  hypothesis: string;
  isSharpe: number | null;
  oosSharpe: number | null;
  isReturnPct: number | null;
  oosReturnPct: number | null;
  oosTrades: number | null;
  marketReturnPct: number | null;
  beatsMarket: boolean;
  cycleNumber: number;
  gateName: string;
  terminationReason: string;
  degradation: number | null;
  score: number | null;
  accepted: boolean;
  error: string | null;
  ts: string;
}

export interface AssetPerformance {
  id: number;
  symbol: string;
  assetClass: string;
  dataProvider: string;
  isSharpe: number;
  isReturnPct: number;
  isMaxDrawdownPct: number;
  isTrades: number;
  oosSharpe: number;
  oosReturnPct: number;
  oosMaxDrawdownPct: number;
  oosWinRatePct: number;
  oosTrades: number;
  oosExpectancyPct: number;
  holdoutSharpe: number;
  holdoutReturnPct: number;
  holdoutMaxDrawdownPct: number;
  holdoutWinRatePct: number;
  holdoutTrades: number;
  holdoutExpectancyPct: number;
  purgeBars: number;
  globalLockboxStatus: string;
  globalLockboxPass: boolean | null;
  globalLockboxSharpe: number;
  globalLockboxReturnPct: number;
  globalLockboxMaxDrawdownPct: number;
  globalLockboxTrades: number;
  marketReturnPct: number;
  beatsMarket: boolean;
  optimizedParams: Record<string, unknown>;
  primaryBenchmarkReturnPct: number;
  spyReturnPct: number;
  oosSortino: number;
  oosCagrPct: number;
  oosCalmar: number;
  oosProfitFactor: number;
  oosVar95Pct: number;
  oosCvar95Pct: number;
  oosUlcerIndex: number;
  psr: number;
  dsr: number;
  oosBullTrades: number;
  oosBearTrades: number;
  oosBullPnl: number;
  oosBearPnl: number;
  oosBullReturnPct: number;
  oosBearReturnPct: number;
  oosBullBearProfitable: boolean;
}

export interface RobustnessCheck { name: string; passed: boolean | null; detail?: string }
export interface EquityPoint { ts: string; equity: number; drawdownPct: number; benchmark: number | null; spy: number | null }
export interface TradePoint { tradeNumber: number; entryTs: string; exitTs: string; returnPct: number; pnl: number; barsHeld: number; reason: string; marketMood: "Bull" | "Bear" | "Unknown" }
export interface DistributionBin { left: number; right: number; count: number }
export interface RobustnessDetail {
  status: string;
  mode: string;
  passed: boolean | null;
  checks: RobustnessCheck[];
  baseMetrics: Record<string, number>;
  confidence: Record<string, number>;
  monteCarlo: Record<string, any>;
  stressTests: Record<string, any>;
  walkForward: Record<string, any>;
  parameterStability: Record<string, any>;
  pbo: Record<string, any>;
  equity: EquityPoint[];
  trades: TradePoint[];
  returnBins: DistributionBin[];
  drawdownBins: DistributionBin[];
}

export interface StrategyDetail extends StrategySummary {
  iterations: BuilderIteration[];
  assetResults: AssetPerformance[];
  params: Record<string, unknown>;
  robustness: RobustnessDetail;
}

export interface TelemetryRollup {
  source: DataSource;
  generatedAt: string;
  rollingRpm: number;
  rollingTpm: number;
  dailyRpd: number;
  totalTokens: number;
  /** Mean wall-clock time to fully build one strategy (ms), 0 if none yet. */
  avgStrategyMs: number;
  /** Number of strategy builds that contributed to avgStrategyMs. */
  strategiesProcessed: number;
  byRole: { role: string; calls: number; tokens: number; avgMs: number }[];
  byWorkflow: { workflowId: string; calls: number; tokens: number; tpm: number; avgStrategyMs: number }[];
  /** All ten physical keys, including agents with no calls yet. */
  perAgent: {
    workflowId: string;
    role: string;
    calls: number;
    totalTokens: number;
    tpm: number;
    rpm: number;
    rpd: number;
    /** The model the agent is CURRENTLY on (latest call). Builders start on
     * gemini-3.8-flash and step down the shared chain as each model's daily
     * budget is spent; tpm/rpm/rpd above are for THIS model only. */
    currentModel: string;
    /** Free-tier caps for currentModel: Flash-Lite 15 RPM / 500 RPD / 250k
     * TPM; Flash 5 RPM / 20 RPD / 250k TPM. */
    rpmLimit: number;
    rpdLimit: number;
    tpmLimit: number;
    /** Every configured Gemini model, including zero-usage ladder rungs, each
     * measured against its own per-model quota. */
    models: {
      model: string;
      rpm: number;
      tpm: number;
      rpd: number;
      rpmLimit: number;
      rpdLimit: number;
      tpmLimit: number;
      /** 1-based position in the fallback chain: the builder ladder for
       * builder roles (1 = gemini-3.8-flash head .. 7 = gemini-3.1-flash-lite
       * terminal), or the research role's best (earliest) rung across its two
       * ladders -- see `stages` for the true per-job order. */
      rung: number;
      /** Research role only: which job(s) this model serves and at what rung
       * in EACH job's own independent ladder. A model can appear in both URL
       * discovery and summarization at two different priorities. Empty for
       * builder roles. */
      stages: { stage: "summarization"; rung: number }[];
    }[];
    avgResponseMs: number;
    lastResponseMs: number | null;
    lastCalledAt: string;
    lastStatus: string;
    /** Builder 3 only: free local in-sample sweeps run today (no API quota). */
    localSweeps: number;
  }[];
  recent: {
    ts: string;
    workflowId: string;
    role: string;
    model: string;
    totalTokens: number;
    durationMs: number;
    status: string;
  }[];
  /** Search-first discovery. Tavily is the only active provider (TAVILY_ONLY=1);
   * everything else is parked. Counts come from the durable frontier tables. */
  discovery: {
    provider: string;
    dailyCap: number;
    queries: number;
    urlsAdded: number;
    urlsSurvived: number;
    lastQueryAt: string;
    frontier: { pending: number; fetched: number; rejected: number; dead: number; parked: number };
    /** Tavily URLs queued since Pacific midnight. */
    addedToday: number;
    /** Billed Tavily calls this UTC day, from provider_daily_usage. */
    callsToday: number;
    /** Tavily answered 432/433 today: its plan quota is spent until tomorrow. */
    exhaustedToday: boolean;
    docs: { cached: number; used: number; other: number };
  };
}

export interface StrategyFailure {
  id: number;
  ts: string;
  strategyId: string | null;
  name: string;
  sourceUrl: string;
  stage: string;
  status: string;
  error: string;
  category: "llm_syntax" | "financial_gate" | "data_source" | "input_validation" | "runtime";
  categoryLabel: string;
  origin: string;
  explanation: string;
}

export interface FailuresPayload {
  source: DataSource;
  generatedAt: string;
  total: number;
  failures: StrategyFailure[];
}

export interface FetchFailure {
  id: number;
  ts: string;
  url: string;
  domain: string;
  status: number | null;
  error: string;
  permanent: boolean;
}

export interface FetchFailuresPayload {
  source: DataSource;
  generatedAt: string;
  total: number;
  byDomain: { domain: string; count: number; lastStatus: number | null }[];
  failures: FetchFailure[];
}
