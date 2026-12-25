export type Gate = { name: string; passed: boolean; detail: string };
export type Candidate = {
  side: "LONG" | "SHORT"; setups: string[]; timeframes: string[]; opposite_timeframes: string[]; valid: boolean; published: boolean;
  entry?: number; sl?: number; tp?: number; sl_distance?: number; tp_distance?: number; rr?: number; p_tp?: number; p_sl?: number; p_timeout?: number;
  base_tp?: number; ev?: number; expected_minutes?: number | null; agreement?: number; gates: Gate[]; explanation: string;
  models: Record<string, { p_tp: number; p_sl: number; p_timeout: number }>;
};
export type Regime = { trend: string; volatility: string; phase: string };
export type Decision = {
  id: number; created_at: string; candle_close: string; action: "LONG" | "SHORT" | "NO TRADE"; message: string; model_version: string | null; model_deployed: boolean;
  price: number | null; gates: Gate[]; candidates: Candidate[]; regime: Record<string, Regime | null>; stale?: boolean; error?: string | null;
  outlook: { p_up: number; p_down: number; expected_volatility_pct: number | null; last_volatility_pct: number } | null;
};
export type Training = { state: string; progress?: number; message?: string };
export type Status = {
  engine: { reachable: boolean; state: string; problems: string[] }; engine_url: string; price: { price: number; stale: boolean; source: string } | null; error: string | null;
  updated_at: string | null; active_version: string | null; latest_version: string | null; training: Training; signals: number; open_signals: number; paper_equity: number; capital: number;
  drift: Drift | null;
};
export type Drift = { suspended: string | null; shifted_pct: number | null; features: { feature: string; psi: number }[] };
export type Signal = {
  id: number; decision_id: number; pair: string; direction: "LONG" | "SHORT"; opened_at: string; entry: number; sl: number; tp: number; sl_distance: number; tp_distance: number; rr: number;
  p_tp: number | null; base_tp: number | null; ev: number | null; expected_minutes: number | null; setups: string[]; timeframes: string[]; explanation: string; status: string; outcome: string | null;
  net_r: number | null; pnl: number | null; exit_price: number | null; closed_at: string | null; minutes: number | null;
};
export type Metrics = {
  trades: number; net_profit: number; roi_pct: number; final_capital?: number; win_rate_pct?: number; profit_factor?: number | null; max_drawdown_pct?: number; sharpe?: number | null;
  sortino?: number | null; average_win?: number; average_loss?: number; average_r?: number; average_r_low?: number | null; average_r_high?: number | null; average_minutes?: number;
  longs?: number; shorts?: number; monthly?: { month: string; return_pct: number }[];
};
export type Point = { time: string; value: number };
export type Trade = { opened_at: string; closed_at: string; side: string; entry: number; exit: number; sl: number; tp: number; rr: number; outcome: string; net_r: number; pnl: number; minutes: number; p_tp: number | null };
export type Backtest = { version: string; metrics: Metrics; candidates: number; equity: Point[]; trades: Trade[]; note: string };
export type Technical = {
  timeframe: string; closed_at: string; close: number; indicators: Record<string, number | null>; levels: Record<string, number | null>; fibonacci: { ratio: number; price: number }[]; structure: string[];
  candles: { time: number; open: number; high: number; low: number; close: number; ema20: number | null; ema50: number | null; ema200: number | null }[];
  patterns: { time: string; name: string; age: number; direction: string; kind: string; price: number }[];
};
export type MultiRow = { timeframe: string; closed_at: string; close: number; trend: string; trend_value: number; volatility?: string; phase?: string; rsi?: number; adx?: number; macd_hist_atr?: number; distance_ema50_atr?: number; structure?: string[] };
export type Score = { count: number; log_loss: number; base_log_loss: number; skill_pct: number; brier_tp: number; base_brier_tp: number; calibration_error: number; tp_rate: number };
export type Report = {
  version: string; created_at: string; data_end: string; holdout_start: string; deployable: boolean; decision?: string; chosen: Record<string, string[]>; min_ev: number;
  checks: { name: string; passed: boolean; detail: string }[]; comparison: { side: string; model: string; folds_won: number; folds: number; selected: boolean; test: Score; holdout?: Score }[];
  fold_scores: { side: string; fold: string; holdout: boolean; model: string; log_loss: number; base_log_loss: number }[];
  reliability: Record<string, { curve: { predicted: number; observed: number; count: number }[]; error: number }>;
  importance: Record<string, { feature: string; share: number }[]>; backtest: { test: Metrics; holdout: Metrics; setups_only: { test: Metrics; holdout: Metrics } };
  auxiliary: { direction?: { brier: number; base_brier: number; accuracy_pct: number }; volatility?: { mae_log: number; naive_mae_log: number }; duration_long?: Mae; duration_short?: Mae };
};
type Mae = { mae_minutes: number; naive_mae_minutes: number };
export type Models = {
  active: string | null; titles: Record<string, string>; training: Training; drift: Drift | null;
  versions: { version: string; created_at: string; active: boolean; deployable: boolean; decision?: string; chosen: Record<string, string[]>; test: Metrics; holdout: Metrics }[];
  live: { count: number; minimum: number; by_version: { version: string; count: number; tp_rate: number; predicted_tp: number; brier: number; base_brier: number; skill_pct: number | null }[] };
};
export type NewsItem = { id: number; title: string; url: string; source: string; collected_at: string; published_at: string | null; sentiment: number; relevance: number; topics: string[] };
export type Fundamentals = {
  values: { title: string; series: string; value: number; unit: string; ts: string; available_at: string }[]; events: { title: string; category: string; scheduled_at: string; url: string }[];
  news: { count: number; sentiment: number; topics: { topic: string; title: string; count: number; sentiment: number; contradictory: boolean }[]; contradictions: { topic: string; positive: NewsItem; negative: NewsItem }[]; items: NewsItem[] } | null;
};
export type Config = Record<string, number | boolean>;
export type Measure = { count: number; mean_r: number | null; p: number; win_rate: number | null; baseline_r?: number | null };
export type Zone = "discovery" | "confirmation" | "final";
export type Moment = {
  id: string; searcher: string; side: "LONG" | "SHORT"; risk_reward: number; hours: number; criteria: string[]; score: number; status: string; checks: { name: string; passed: boolean; detail: string }[];
  periods: Record<Zone, Measure>; years: { year: number; count: number; mean_r: number; total_r: number }[]; paths: Record<Zone, { hour: number; value: number }[]>; occurrences: { time: string; price: number; net_r: number }[];
};
export type MomentRun = { run: number; created_at: string; seconds: number; rounds: number; hypotheses: number; alpha: number; chance_score: number; tradable?: Record<Zone, number>; best_score: number | null; confirmed: number; zones: Record<Zone, [string, string]>; history: { round: number; real: number; chance: number }[]; moments: Moment[] };
export type Declic = {
  id: string; model: string; share: string; side: "LONG" | "SHORT"; status: string; p: number; checks: { name: string; passed: boolean; detail: string }[]; criteria: string[]; worst_dip_r: number | null;
  periods: Record<"test" | "final", Measure & { baseline_r: number; moves: number; usual_moves: number }>; path: { hour: number; value: number }[]; occurrences: { time: string; price: number; stop: number; net_r: number }[];
};
export type Declics = {
  report: { run: number; alpha: number; tried: number; instants: number; folds: number; risk_reward: number; hours: number; seconds: number; confirmed: number; models: Record<string, string>; triggers: Declic[] } | null;
  checked: string | null; present: string[]; watched: { id: string; status: string; side: "LONG" | "SHORT"; live: (Measure & { open: number }) | null }[];
};
export type Moments = {
  declics: Declics;
  search: Training & { history?: { round: number; real: number; chance: number }[] }; searchers: Record<string, string>; reports: MomentRun[]; present: { id: string; side: number }[];
  watched: { id: string; status: string; criteria: string[]; live: (Measure & { open: number }) | null }[];
};
