/**
 * API client for the XAUUSD Hybrid AI Trading Platform.
 */

const API_BASE = process.env.NEXT_PUBLIC_API_URL || '';

export interface Candle {
  timestamp: number;
  open: number;
  high: number;
  low: number;
  close: number;
  volume: number;
  instrument: string;
  timeframe: string;
}

export interface CandlesResponse {
  instrument: string;
  timeframe: string;
  count: number;
  candles: Candle[];
}

export interface SMCStructure {
  swing_highs: { timestamp: number; price: number }[];
  swing_lows: { timestamp: number; price: number }[];
  active_fvgs: { timestamp: number; type: 'BULLISH' | 'BEARISH'; top: number; bottom: number }[];
  recent_bos: { timestamp: number; direction: 'BULLISH' | 'BEARISH'; price: number }[];
  recent_choch: { timestamp: number; direction: 'BULLISH' | 'BEARISH'; price: number }[];
  order_blocks: { timestamp: number; direction: 'BULLISH' | 'BEARISH'; price: number }[];
  liquidity_sweeps: { timestamp: number; direction: 'BULLISH' | 'BEARISH'; price: number }[];
  ict_2022_setups?: { timestamp: number; type: 'BULLISH' | 'BEARISH'; price: number }[];
  silver_bullet_setups?: { timestamp: number; type: 'BULLISH' | 'BEARISH'; price: number }[];
}

export interface MarketFeaturesResponse {
  instrument: string;
  timeframe: string;
  timestamp: number;
  current_price: number;
  regime: {
    regime_label: string;
    regime_code: number;
    efficiency_ratio: number;
    trend_slope: number;
    is_trending: boolean;
    is_ranging: boolean;
    is_expansion: boolean;
    session: string;
  };
  indicators: {
    ema_9: number;
    ema_20: number;
    ema_50: number;
    ema_100: number;
    ema_200: number;
    ema_alignment: number;
    rsi_14: number;
    macd_line: number;
    macd_signal: number;
    macd_hist: number;
    atr_14: number;
    bb_upper: number;
    bb_middle: number;
    bb_lower: number;
    bb_bandwidth: number;
    stoch_rsi_k: number;
    stoch_rsi_d: number;
  };
  smc: SMCStructure;
}

export interface ModelSetupItem {
  model_key: string;
  model_name: string;
  direction: 'BUY' | 'SELL' | 'WAIT';
  entry_price: number;
  stop_loss: number;
  take_profit: number;
  risk_reward_ratio: number;
  risk_distance_usd: number;
  confidence_pct: number;
  why_explanation: string;
  key_drivers: string[];
}

export interface PredictionResponse {
  instrument: string;
  timeframe: string;
  prediction_timestamp: number;
  direction: 'BUY' | 'SELL' | 'WAIT';
  bullish_probability: number;
  bearish_probability: number;
  neutral_probability: number;
  confidence: number;
  market_regime: string;
  entry_reference_price: number;
  stop_loss_reference: number;
  take_profit_reference: number;
  take_profit_2?: number;
  risk_reward_ratio: number;
  model_version: string;
  contributing_features: {
    tp1?: number;
    tp2?: number;
    sl?: number;
    entry?: number;
    top_technical_drivers?: string[];
    top_smc_drivers?: string[];
    active_ict_setups?: string[];
    all_model_setups?: ModelSetupItem[];
    submodel_agreement?: {
      tech_prediction?: number;
      smc_prediction?: number;
      price_action_prediction?: number;
      volume_profile_prediction?: number;
      footprint_prediction?: number;
    };
  };
  signal_status?: 'SCANNING' | 'PENDING_TRIGGER' | 'IN_POSITION' | 'TRADE_COMPLETED_TP' | 'TRADE_COMPLETED_SL' | 'ACTIVE' | 'TP1_HIT' | 'TP2_HIT' | 'STOPPED_OUT' | 'EXPIRED' | 'WAITING';
  current_r_multiple?: number;
  is_setup_locked?: boolean;
  setup_id?: string;
  entry_range_low?: number;
  entry_range_high?: number;
  trigger_price?: number;
  show_chart_lines?: boolean;
  trade_ended_reason?: string;
  ai_recommendation_text?: string;
  distance_to_trigger?: number;
  setup_validity?: 'VALID' | 'TRIGGERED' | 'INVALIDATED' | 'EXPIRED' | 'SCANNING' | string;
  is_valid_to_trade?: boolean;
  validity_reason?: string;
  validity_checks?: {
    structure_intact?: boolean;
    target_not_frontrun?: boolean;
    macro_news_safe?: boolean;
    time_decay_valid?: boolean;
    risk_reward_viable?: boolean;
    [key: string]: boolean | undefined;
  };
  bars_elapsed?: number;
}

export interface ModelInfo {
  version: string;
  name: string;
  is_active: boolean;
  confidence_threshold: number;
  submodels: string[];
  train_date?: string;
}

export interface PerformanceResponse {
  model_version: string;
  directional_accuracy: number;
  selective_accuracy: number;
  coverage_pct: number;
  f1_score: number;
  expected_calibration_error: number;
  brier_score: number;
  confusion_matrix: {
    labels: string[];
    matrix: number[][];
  };
  regime_accuracies: Record<string, number>;
}

export interface TradeRecord {
  entry_time: number;
  exit_time: number;
  direction: 'BUY' | 'SELL';
  entry_price: number;
  exit_price: number;
  stop_loss: number;
  take_profit: number;
  position_size_oz: number;
  pnl_usd: number;
  pnl_pct: number;
  r_multiple: number;
  exit_reason: string;
  failure_cause?: string;
  lesson_learned?: string;
}

export interface TradeForensicsItem {
  entry_time: number;
  exit_time: number;
  direction: string;
  entry_price: number;
  exit_price: number;
  pnl_usd: number;
  r_multiple: number;
  exit_reason: string;
  failure_cause: string;
  failure_explanation: string;
  lesson_learned: string;
  market_regime: string;
  adx: number;
  rsi: number;
  atr: number;
}

export interface ForensicsSummary {
  total_losses_analyzed: number;
  cause_distribution: Record<string, number>;
  top_failure_cause: string;
  key_lessons: string[];
  sample_diagnoses: TradeForensicsItem[];
}

export interface MonthlyPerformanceItem {
  year: number;
  month: number;
  period: string;
  total_trades: number;
  winning_trades: number;
  losing_trades: number;
  win_rate_pct: number;
  net_profit: number;
  profit_factor: number;
}

export interface BacktestResponse {
  initial_balance: number;
  final_balance: number;
  total_net_profit: number;
  return_pct: number;
  total_trades: number;
  winning_trades: number;
  losing_trades: number;
  breakeven_trades?: number;
  win_rate_pct: number;
  win_rate_with_be_pct?: number;
  profit_factor: number;
  max_drawdown_usd: number;
  max_drawdown_pct: number;
  sharpe_ratio: number;
  avg_trade_usd: number;
  avg_r_multiple: number;
  equity_curve: number[];
  trades: TradeRecord[];
  monthly_breakdown?: MonthlyPerformanceItem[];
  forensics?: ForensicsSummary;
}

export interface ModelComparisonItem {
  model_key: string;
  model_name: string;
  optimal_timeframe?: string;
  sl_tp_logic: string;
  total_trades: number;
  winning_trades?: number;
  losing_trades?: number;
  breakeven_trades?: number;
  win_rate_pct: number;
  win_rate_with_be_pct?: number;
  total_net_profit: number;
  return_pct: number;
  profit_factor: number;
  max_drawdown_pct: number;
  avg_r_multiple: number;
}

export interface BacktestComparisonResponse {
  results: ModelComparisonItem[];
  best_model_by_profit: string;
  best_model_by_winrate: string;
}

export interface MarketStatus {
  instrument: string;
  is_market_open: boolean;
  status_code: string;
  status_message: string;
  current_utc_time: string;
  data_source_mode: string;
  latest_candle_time_utc: string;
  latest_available_price: number;
  total_stored_m5_candles: number;
}

export async function fetchMarketStatus(instrument: string = 'XAUUSD'): Promise<MarketStatus> {
  const res = await fetch(`${API_BASE}/api/market/status?instrument=${instrument}`);
  if (!res.ok) throw new Error(`Market status fetch failed: ${res.statusText}`);
  return res.json();
}

export async function fetchCandles(
  instrument: string = 'XAUUSD',
  timeframe: string = 'M5',
  limit: number = 300
): Promise<CandlesResponse> {
  const res = await fetch(`${API_BASE}/api/market/candles?instrument=${instrument}&timeframe=${timeframe}&limit=${limit}`);
  if (!res.ok) throw new Error(`Candle fetch failed: ${res.statusText}`);
  return res.json();
}

export async function fetchMarketFeatures(instrument: string = 'XAUUSD', timeframe: string = 'M5', limit: number = 100): Promise<MarketFeaturesResponse> {
  const res = await fetch(`${API_BASE}/api/market/features?instrument=${instrument}&timeframe=${timeframe}&limit=${limit}`);
  if (!res.ok) throw new Error(`Features fetch failed: ${res.statusText}`);
  return res.json();
}

export async function fetchAIPrediction(instrument: string = 'XAUUSD', timeframe: string = 'M5'): Promise<PredictionResponse> {
  const res = await fetch(`${API_BASE}/api/ai/prediction?instrument=${instrument}&timeframe=${timeframe}`);
  if (!res.ok) throw new Error(`Prediction fetch failed: ${res.statusText}`);
  return res.json();
}

export async function resetAISignal(instrument: string = 'XAUUSD', timeframe: string = 'M5'): Promise<{ status: string; message: string }> {
  const res = await fetch(`${API_BASE}/api/ai/signal/reset?instrument=${instrument}&timeframe=${timeframe}`, {
    method: 'POST',
  });
  if (!res.ok) throw new Error(`Signal reset failed: ${res.statusText}`);
  return res.json();
}

export async function fetchModelPerformance(instrument: string = 'XAUUSD', version: string = 'v1.0.0'): Promise<PerformanceResponse> {
  const res = await fetch(`${API_BASE}/api/ai/performance?instrument=${instrument}&version=${version}`);
  if (!res.ok) throw new Error(`Performance fetch failed: ${res.statusText}`);
  return res.json();
}

export async function fetchModels(): Promise<{ active_version: string; models: ModelInfo[] }> {
  const res = await fetch(`${API_BASE}/api/ai/models`);
  if (!res.ok) throw new Error(`Models fetch failed: ${res.statusText}`);
  return res.json();
}

export async function triggerRetrain(
  version: string,
  threshold: number,
  testRatio: number = 0.3,
  adminKey: string = 'xauusd-admin-secret-key',
  learnFromMistakes: boolean = true
): Promise<any> {
  const res = await fetch(`${API_BASE}/api/ai/train`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      'X-Admin-Key': adminKey,
    },
    body: JSON.stringify({
      version,
      threshold,
      test_ratio: testRatio,
      learn_from_mistakes: learnFromMistakes,
    }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || 'Retrain request failed');
  }
  return res.json();
}

export async function activateModel(
  version: string,
  adminKey: string = 'xauusd-admin-secret-key'
): Promise<any> {
  const res = await fetch(`${API_BASE}/api/ai/models/activate`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      'X-Admin-Key': adminKey,
    },
    body: JSON.stringify({ version }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || 'Activate request failed');
  }
  return res.json();
}

export async function deleteModel(
  version: string,
  adminKey: string = 'xauusd-admin-secret-key'
): Promise<any> {
  const res = await fetch(`${API_BASE}/api/ai/models/${version}`, {
    method: 'DELETE',
    headers: {
      'Content-Type': 'application/json',
      'X-Admin-Key': adminKey,
    },
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || 'Delete request failed');
  }
  return res.json();
}

export interface NewsEventItem {
  id: string;
  title: string;
  currency: string;
  impact: string;
  event_time_utc: string;
  category: string;
  description: string;
  blackout_before_mins: number;
  blackout_after_mins: number;
  minutes_until_event?: number;
  is_blackout_now: boolean;
}

export interface NewsCalendarStatus {
  is_blackout_active: boolean;
  active_event?: string;
  minutes_delta_from_event?: number;
  minutes_until_next_event?: number;
  next_event_title?: string;
  next_event_time_utc?: string;
  upcoming_events: NewsEventItem[];
}

export async function fetchNewsCalendarStatus(limit: number = 8, bufferMins: number = 30): Promise<NewsCalendarStatus> {
  const res = await fetch(`${API_BASE}/api/market/news-calendar?limit=${limit}&buffer_mins=${bufferMins}`);
  if (!res.ok) throw new Error(`News calendar fetch failed: ${res.statusText}`);
  return res.json();
}

export async function runBacktest(params: {
  version?: string;
  model_type?: string;
  timeframe?: string;
  session_window?: string;
  initial_capital?: number;
  spread?: number;
  slippage?: number;
  risk_per_trade?: number;
  threshold?: number;
  max_holding_bars?: number;
  enable_breakeven?: boolean;
  breakeven_r?: number;
  enable_partial_tp?: boolean;
  partial_tp_r?: number;
  only_killzones?: boolean;
  use_h1_gatekeeper?: boolean;
  learn_from_mistakes?: boolean;
  filter_high_impact_news?: boolean;
  news_blackout_mins?: number;
  exclude_asian_session?: boolean;
  use_full_history?: boolean;
  strict_structural_entry?: boolean;
  target_rr?: number;
  post_loss_cooldown_bars?: number;
}): Promise<BacktestResponse> {
  const res = await fetch(`${API_BASE}/api/backtest/run`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
  });
  if (!res.ok) throw new Error(`Backtest failed: ${res.statusText}`);
  return res.json();
}

export async function runBacktestComparison(params?: {
  version?: string;
  timeframe?: string;
  session_window?: string;
  initial_capital?: number;
  spread?: number;
  slippage?: number;
  risk_per_trade?: number;
  threshold?: number;
  max_holding_bars?: number;
  enable_breakeven?: boolean;
  breakeven_r?: number;
  enable_partial_tp?: boolean;
  partial_tp_r?: number;
  only_killzones?: boolean;
  use_h1_gatekeeper?: boolean;
  learn_from_mistakes?: boolean;
  filter_high_impact_news?: boolean;
  news_blackout_mins?: number;
  exclude_asian_session?: boolean;
  use_full_history?: boolean;
  strict_structural_entry?: boolean;
  target_rr?: number;
  post_loss_cooldown_bars?: number;
}): Promise<BacktestComparisonResponse> {
  const res = await fetch(`${API_BASE}/api/backtest/compare`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params || {}),
  });
  if (!res.ok) throw new Error(`Model comparison failed: ${res.statusText}`);
  return res.json();
}

export async function fetchBacktestResults(): Promise<BacktestResponse> {
  const res = await fetch(`${API_BASE}/api/backtest/results`);
  if (!res.ok) throw new Error(`Backtest results fetch failed: ${res.statusText}`);
  return res.json();
}

export async function evaluatePredictions(horizonBars: number = 3, sampleLimit: number = 100): Promise<any> {
  const res = await fetch(`${API_BASE}/api/ai/predictions/evaluate`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ horizon_bars: horizonBars, sample_limit: sampleLimit }),
  });
  if (!res.ok) throw new Error(`Evaluation failed: ${res.statusText}`);
  return res.json();
}

export async function fetchHealth(): Promise<any> {
  const res = await fetch(`${API_BASE}/api/health`);
  if (!res.ok) throw new Error('Health check failed');
  return res.json();
}

export interface PaperPosition {
  position_id: string;
  instrument: string;
  direction: 'BUY' | 'SELL';
  entry_time: number;
  entry_price: number;
  size_oz: number;
  stop_loss: number;
  take_profit: number;
  risk_usd: number;
  current_price: number;
  unrealized_pnl: number;
}

export interface PaperAccountSummary {
  initial_balance: number;
  balance: number;
  equity: number;
  net_profit: number;
  return_pct: number;
  total_trades: number;
  winning_trades: number;
  losing_trades: number;
  win_rate_pct: number;
  profit_factor: number;
  open_position: PaperPosition | null;
  is_running: boolean;
}

export async function fetchPaperAccount(): Promise<PaperAccountSummary> {
  const res = await fetch(`${API_BASE}/api/paper/account`);
  if (!res.ok) throw new Error('Paper account fetch failed');
  return res.json();
}

export async function fetchPaperTrades(): Promise<any[]> {
  const res = await fetch(`${API_BASE}/api/paper/trades`);
  if (!res.ok) throw new Error('Paper trades fetch failed');
  return res.json();
}

export async function startPaperTrading(): Promise<any> {
  const res = await fetch(`${API_BASE}/api/paper/start`, { method: 'POST' });
  if (!res.ok) throw new Error('Start paper trading failed');
  return res.json();
}

export async function stopPaperTrading(): Promise<any> {
  const res = await fetch(`${API_BASE}/api/paper/stop`, { method: 'POST' });
  if (!res.ok) throw new Error('Stop paper trading failed');
  return res.json();
}

// ============================================================================
// Google Gemini AI Chat & Real-Time Chart Analysis
// ============================================================================

export interface LLMModelItem {
  id: string;
  name: string;
  provider: 'gemini' | 'local';
  provider_name: string;
  description: string;
  strengths: string[];
  has_reasoning: boolean;
  context_window: string;
  pricing: string;
  is_default: boolean;
}

export interface ChatMessageItem {
  role: 'system' | 'user' | 'assistant';
  content: string;
  reasoning_content?: string;
  timestamp?: string;
}

export interface ChartContextPayload {
  instrument: string;
  timeframe: string;
  current_price?: number;
  candle_high?: number;
  candle_low?: number;
  atr_14?: number;
  rsi_14?: number;
  market_regime?: string;
  signal_status?: string;
  direction?: string;
  confidence?: number;
  entry_range_low?: number;
  entry_range_high?: number;
  trigger_price?: number;
  stop_loss?: number;
  take_profit_1?: number;
  take_profit_2?: number;
  setup_validity?: string;
  validity_reason?: string;
  recent_candles?: any[];
  smc_details?: any;
  macro_news_safe?: boolean;
}

export interface ChatRequestPayload {
  messages: { role: string; content: string }[];
  provider: string;
  model: string;
  api_key?: string;
  chart_context?: ChartContextPayload;
  temperature?: number;
  max_tokens?: number;
}

export interface ChatResponsePayload {
  provider: string;
  model: string;
  content: string;
  reasoning_content?: string | null;
  chart_summary?: string | null;
  created_at: string;
}

export async function fetchChatModels(): Promise<LLMModelItem[]> {
  const res = await fetch(`${API_BASE}/api/llm/models`);
  if (!res.ok) throw new Error('Failed to fetch LLM models');
  return res.json();
}

export async function fetchProviderStatus(): Promise<Record<string, any>> {
  const res = await fetch(`${API_BASE}/api/llm/status`);
  if (!res.ok) throw new Error('Failed to fetch provider status');
  return res.json();
}

export async function sendChatMessage(payload: ChatRequestPayload): Promise<ChatResponsePayload> {
  const res = await fetch(`${API_BASE}/api/llm/chat`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: 'Chat request failed' }));
    throw new Error(err.detail || 'Chat request failed');
  }
  return res.json();
}

export interface VerifyGeminiKeyResponse {
  valid: boolean;
  message: string;
  available_models: string[];
}

export async function verifyGeminiKey(apiKey: string): Promise<VerifyGeminiKeyResponse> {
  const res = await fetch(`${API_BASE}/api/llm/verify-gemini`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ api_key: apiKey }),
  });
  if (!res.ok) {
    throw new Error('Failed to verify Google Gemini API key');
  }
  return res.json();
}

export async function resetPaperAccount(balance: number = 10000): Promise<any> {
  const res = await fetch(`${API_BASE}/api/paper/reset?initial_balance=${balance}`, { method: 'POST' });
  if (!res.ok) throw new Error('Reset paper account failed');
  return res.json();
}

export async function triggerPaperTick(): Promise<any> {
  const res = await fetch(`${API_BASE}/api/paper/tick`, { method: 'POST' });
  if (!res.ok) throw new Error('Paper tick failed');
  return res.json();
}

// ============================================================================
// MetaTrader 5 (MT5) Demo Bridge & Gemini Auto/Manual Execution
// ============================================================================

export interface MT5StatusResponse {
  package_installed: boolean;
  connected: boolean;
  active_instrument?: string;
  supported_instruments?: string[];
  algo_trading_enabled?: boolean;
  error?: string | null;
  account?: {
    login: number;
    name: string;
    server: string;
    currency: string;
    balance: number;
    equity: number;
    profit: number;
    margin_free: number;
    leverage: number;
    trade_mode: string;
    is_demo: boolean;
  };
  symbol_tick?: {
    symbol: string;
    bid: number;
    ask: number;
    spread_points: number;
    digits: number;
    volume_min: number;
    volume_max: number;
    volume_step: number;
  };
  open_positions?: {
    ticket: number;
    account_id?: string | null;
    account_label?: string;
    login?: number;
    symbol: string;
    type: 'BUY' | 'SELL';
    volume: number;
    price_open: number;
    price_current: number;
    sl: number;
    tp: number;
    profit: number;
    magic: number;
    comment: string;
    time: string;
  }[];
  risk_config?: {
    demo_only: boolean;
    trading_mode?: 'standard' | 'scalp';
    training_mode?: boolean;
    max_risk_pct: number;
    max_lot_size: number;
    max_open_positions: number;
    max_spread_points: number;
    min_confidence: number;
  };
  accounts?: {
    id: string;
    label: string;
    login: number;
    server: string;
    terminal_path?: string | null;
    enabled: boolean;
    last_balance?: number | null;
    last_equity?: number | null;
    last_trade_mode?: string | null;
    last_status?: string | null;
  }[];
  auto_trader?: {
    running: boolean;
    trading_mode: string;
    model: string;
    interval_seconds: number;
    auto_close_enabled?: boolean;
    last_check_at?: string | null;
    last_action?: string | null;
    trades_executed: number;
    trades_closed?: number;
    logs: { time: string; type: string; message: string }[];
  };
}

export async function fetchMT5Status(): Promise<MT5StatusResponse> {
  const res = await fetch(`${API_BASE}/api/mt5/status`);
  if (!res.ok) throw new Error('MT5 status fetch failed');
  return res.json();
}

export async function setMT5Instrument(instrument: string): Promise<MT5StatusResponse> {
  const res = await fetch(`${API_BASE}/api/mt5/instrument`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ instrument }),
  });
  if (!res.ok) throw new Error('Failed to switch MT5 instrument');
  return res.json();
}

export interface MT5JournalEntry {
  id: string;
  ticket: number;
  account_label: string;
  symbol: string;
  direction: string;
  volume: number;
  entry_price: number;
  close_price?: number | null;
  profit?: number | null;
  status: 'OPEN' | 'CLOSED';
  trading_mode: string;
  reason: string;
  close_reason?: string | null;
  opened_at: string;
  closed_at?: string | null;
}

export interface MT5JournalSummary {
  instrument?: string;
  total_trades: number;
  closed_trades: number;
  open_trades: number;
  wins: number;
  losses: number;
  win_rate: number;
  total_pnl: number;
  avg_win: number;
  avg_loss: number;
  profit_factor: number;
  recent_trades: MT5JournalEntry[];
}

export async function fetchMT5Journal(sync = false, limit = 15, instrument?: string): Promise<MT5JournalSummary> {
  const instQ = instrument ? `&instrument=${encodeURIComponent(instrument)}` : '';
  const res = await fetch(`${API_BASE}/api/mt5/journal?sync=${sync}&limit=${limit}${instQ}`);
  if (!res.ok) throw new Error('MT5 journal fetch failed');
  return res.json();
}

export async function connectMT5(payload: {
  login?: number;
  password?: string;
  server?: string;
  terminal_path?: string;
}): Promise<MT5StatusResponse> {
  const res = await fetch(`${API_BASE}/api/mt5/connect`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (!res.ok) throw new Error('MT5 connect failed');
  return res.json();
}

export async function disconnectMT5(): Promise<any> {
  const res = await fetch(`${API_BASE}/api/mt5/disconnect`, { method: 'POST' });
  if (!res.ok) throw new Error('MT5 disconnect failed');
  return res.json();
}

export async function updateMT5RiskConfig(payload: {
  demo_only: boolean;
  trading_mode: 'standard' | 'scalp';
  training_mode?: boolean;
  max_risk_pct: number;
  max_lot_size: number;
  max_open_positions: number;
  max_spread_points: number;
  min_confidence: number;
}): Promise<any> {
  const res = await fetch(`${API_BASE}/api/mt5/risk-config`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (!res.ok) throw new Error('Failed to update MT5 risk config');
  return res.json();
}

export async function executeMT5Order(payload: {
  direction: 'BUY' | 'SELL';
  stop_loss: number;
  take_profit: number;
  volume?: number;
  comment?: string;
}): Promise<any> {
  const res = await fetch(`${API_BASE}/api/mt5/order`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (!res.ok) throw new Error('MT5 order failed');
  return res.json();
}

export async function closeMT5Position(ticket: number, accountId?: string | null): Promise<any> {
  const qs = accountId ? `?account_id=${encodeURIComponent(accountId)}` : '';
  const res = await fetch(`${API_BASE}/api/mt5/close/${ticket}${qs}`, { method: 'POST' });
  if (!res.ok) throw new Error('MT5 close position failed');
  return res.json();
}

export async function runGeminiMT5Trade(payload: {
  model?: string;
  api_key?: string;
  auto_execute: boolean;
  trading_mode?: 'standard' | 'scalp';
  current_price?: number;
  timeframe?: string;
  market_regime?: string;
  model_e_direction?: string;
  model_e_confidence?: number;
  recent_candles?: any[];
}): Promise<any> {
  const res = await fetch(`${API_BASE}/api/mt5/gemini-trade`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: 'Gemini MT5 trade failed' }));
    throw new Error(err.detail || 'Gemini MT5 trade failed');
  }
  return res.json();
}

export async function startMT5AutoTrader(payload: {
  trading_mode: 'standard' | 'scalp';
  model?: string;
  api_key?: string;
  interval_seconds?: number;
  auto_close_enabled?: boolean;
}): Promise<any> {
  const res = await fetch(`${API_BASE}/api/mt5/auto/start`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (!res.ok) throw new Error('Failed to start Autonomous AI Trader');
  return res.json();
}

export async function manageMT5PositionsWithGemini(payload: {
  model?: string;
  api_key?: string;
  auto_execute: boolean;
  trading_mode?: 'standard' | 'scalp';
}): Promise<any> {
  const res = await fetch(`${API_BASE}/api/mt5/gemini-manage`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (!res.ok) throw new Error('Gemini position review failed');
  return res.json();
}

export async function addMT5Account(payload: {
  label: string;
  login: number;
  password: string;
  server: string;
  terminal_path?: string;
  enabled?: boolean;
}): Promise<any> {
  const res = await fetch(`${API_BASE}/api/mt5/accounts`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (!res.ok) throw new Error('Failed to save MT5 account');
  return res.json();
}

export async function toggleMT5Account(accountId: string, enabled: boolean): Promise<any> {
  const res = await fetch(`${API_BASE}/api/mt5/accounts/${accountId}/toggle`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ enabled }),
  });
  if (!res.ok) throw new Error('Failed to toggle MT5 account');
  return res.json();
}

export async function deleteMT5Account(accountId: string): Promise<any> {
  const res = await fetch(`${API_BASE}/api/mt5/accounts/${accountId}`, { method: 'DELETE' });
  if (!res.ok) throw new Error('Failed to delete MT5 account');
  return res.json();
}

export async function stopMT5AutoTrader(): Promise<any> {
  const res = await fetch(`${API_BASE}/api/mt5/auto/stop`, { method: 'POST' });
  if (!res.ok) throw new Error('Failed to stop Autonomous AI Trader');
  return res.json();
}

