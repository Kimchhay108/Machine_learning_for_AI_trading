'use client';

import React, { useState, useEffect, useRef } from 'react';
import {
  MT5StatusResponse,
  MT5JournalSummary,
  Candle,
  PredictionResponse,
  fetchMT5Status,
  fetchMT5Journal,
  setMT5Instrument,
  connectMT5,
  disconnectMT5,
  updateMT5RiskConfig,
  executeMT5Order,
  closeMT5Position,
  runGeminiMT5Trade,
  startMT5AutoTrader,
  stopMT5AutoTrader,
  manageMT5PositionsWithGemini,
  addMT5Account,
  toggleMT5Account,
  deleteMT5Account,
} from '../lib/api';
import {
  Activity,
  AlertTriangle,
  Bot,
  CheckCircle2,
  Lock,
  Plug,
  Power,
  RefreshCw,
  Shield,
  ShieldCheck,
  TrendingDown,
  TrendingUp,
  XCircle,
  Zap,
} from 'lucide-react';

interface MT5BridgeViewProps {
  currentPrice?: number;
  timeframe?: string;
  prediction?: PredictionResponse | null;
  candles?: Candle[];
}

export default function MT5BridgeView({
  currentPrice = 0,
  timeframe = 'M5',
  prediction,
  candles = [],
}: MT5BridgeViewProps) {
  const [status, setStatus] = useState<MT5StatusResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [connecting, setConnecting] = useState(false);

  // Optional MT5 login credentials (leave blank to attach to already-open MT5 terminal)
  const [login, setLogin] = useState('');
  const [password, setPassword] = useState('');
  const [server, setServer] = useState('');
  const [terminalPath, setTerminalPath] = useState('');

  // Risk Guard settings
  const [tradingMode, setTradingMode] = useState<'standard' | 'scalp'>('standard');
  const [trainingMode, setTrainingMode] = useState<boolean>(false);
  const [maxRiskPct, setMaxRiskPct] = useState(1.0);
  const [maxLotSize, setMaxLotSize] = useState(0.05);
  const [minConfidence, setMinConfidence] = useState(0.65);
  const [demoOnly, setDemoOnly] = useState(true);
  const [savingRisk, setSavingRisk] = useState(false);

  // Gemini proposal & execution
  const [analyzing, setAnalyzing] = useState(false);
  const [executing, setExecuting] = useState(false);
  const [reviewingPositions, setReviewingPositions] = useState(false);
  const [autoTrade, setAutoTrade] = useState(false);
  const [aiIntervalSec, setAiIntervalSec] = useState<number>(20);

  // Multi-account form state
  const [accLabel, setAccLabel] = useState('');
  const [accLogin, setAccLogin] = useState('');
  const [accPassword, setAccPassword] = useState('');
  const [accServer, setAccServer] = useState('');
  const [accPath, setAccPath] = useState('');
  const [savingAcc, setSavingAcc] = useState(false);
  const [proposal, setProposal] = useState<any>(null);
  const [journal, setJournal] = useState<MT5JournalSummary | null>(null);
  const [syncingJournal, setSyncingJournal] = useState(false);
  const [actionBanner, setActionBanner] = useState<{ type: 'ok' | 'err'; text: string } | null>(null);
  const [lastAutoStatus, setLastAutoStatus] = useState<string | null>(null);

  const autoTimerRef = useRef<NodeJS.Timeout | null>(null);
  const autoRunningRef = useRef<boolean>(false);
  const riskDirtyRef = useRef<boolean>(false);
  const latestMarketRef = useRef({ currentPrice, timeframe, prediction, candles });

  useEffect(() => {
    latestMarketRef.current = { currentPrice, timeframe, prediction, candles };
  }, [currentPrice, timeframe, prediction, candles]);

  const refreshStatus = async () => {
    try {
      const s = await fetchMT5Status();
      setStatus(s);
      if (s.risk_config && !riskDirtyRef.current) {
        if (s.risk_config.trading_mode === 'scalp' || s.risk_config.trading_mode === 'standard') {
          setTradingMode(s.risk_config.trading_mode);
        }
        setMaxRiskPct(s.risk_config.max_risk_pct);
        setMaxLotSize(s.risk_config.max_lot_size);
        setMinConfidence(s.risk_config.min_confidence);
        setDemoOnly(s.risk_config.demo_only);
        setTrainingMode(Boolean(s.risk_config.training_mode));
      }
      if (s.auto_trader) {
        setAutoTrade(Boolean(s.auto_trader.running));
        if (s.auto_trader.interval_seconds) {
          setAiIntervalSec(s.auto_trader.interval_seconds);
        }
      }
      fetchMT5Journal(false, 12, s.active_instrument || 'XAUUSD').then(setJournal).catch(() => {});
    } catch (err) {
      console.error('MT5 status error:', err);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    refreshStatus();
    const t = setInterval(refreshStatus, 4000);
    return () => clearInterval(t);
  }, []);

  const handleToggleAutoTrade = async (enable: boolean) => {
    setActionBanner(null);
    try {
      if (enable) {
        const savedKey = typeof window !== 'undefined' ? localStorage.getItem('llm_key_gemini') || undefined : undefined;
        await startMT5AutoTrader({
          trading_mode: tradingMode,
          model: 'gemini-3.5-flash-lite',
          api_key: savedKey,
          interval_seconds: aiIntervalSec,
          auto_close_enabled: true,
        });
        setAutoTrade(true);
        setActionBanner({
          type: 'ok',
          text: `🤖 Autonomous AI Trader STARTED (${tradingMode === 'scalp' ? '1m Scalp' : 'Standard'} • 5s Breakeven + ${aiIntervalSec}s AI). Running 24/7 on backend!`,
        });
      } else {
        await stopMT5AutoTrader();
        setAutoTrade(false);
        setActionBanner({ type: 'ok', text: 'Autonomous AI Trader stopped.' });
      }
      refreshStatus();
    } catch (e: any) {
      setActionBanner({ type: 'err', text: e.message || 'Failed to toggle Autonomous AI Trader' });
    }
  };

  const handleConnect = async () => {
    setConnecting(true);
    setActionBanner(null);
    try {
      const res = await connectMT5({
        login: login.trim() ? Number(login.trim()) : undefined,
        password: password || undefined,
        server: server.trim() || undefined,
        terminal_path: terminalPath.trim() || undefined,
      });
      setStatus(res);
      if (res.connected) {
        setActionBanner({ type: 'ok', text: `Connected to MT5 (${res.account?.trade_mode} #${res.account?.login})` });
      } else {
        setActionBanner({ type: 'err', text: res.error || 'Could not connect to MT5 Desktop.' });
      }
    } catch (e: any) {
      setActionBanner({ type: 'err', text: e.message || 'Connection failed' });
    } finally {
      setConnecting(false);
    }
  };

  const handleDisconnect = async () => {
    setAutoTrade(false);
    await disconnectMT5();
    refreshStatus();
  };

  const handleModeSwitch = async (nextMode: 'standard' | 'scalp') => {
    setTradingMode(nextMode);
    setProposal(null);
    const nextSpread = nextMode === 'scalp' ? 50 : 80;
    try {
      await updateMT5RiskConfig({
        demo_only: demoOnly,
        trading_mode: nextMode,
        training_mode: trainingMode,
        max_risk_pct: maxRiskPct,
        max_lot_size: maxLotSize,
        max_open_positions: 2,
        max_spread_points: nextSpread,
        min_confidence: minConfidence,
      });
      setActionBanner({
        type: 'ok',
        text:
          nextMode === 'scalp'
            ? '⚡ Switched to 1-Minute (M1) Gemini AI Scalp Mode (tight SL $1.20–$3.00, 10s auto-loop).'
            : '🎯 Switched to Standard Intraday Mode (M5/M15 structure, 60s auto-loop).',
      });
    } catch (e) {
      // keep local UI state even if offline
    }
  };

  const isDataCollectionActive = tradingMode === 'scalp' && minConfidence <= 0.50;

  const handlePurposeSwitch = async (purpose: 'trade' | 'train') => {
    const nextMode: 'standard' | 'scalp' = purpose === 'train' ? 'scalp' : tradingMode;
    const nextConfidence = purpose === 'train' ? (minConfidence <= 0.50 ? minConfidence : 0.45) : (minConfidence > 0.50 ? minConfidence : 0.65);
    const nextSpread = nextMode === 'scalp' ? 50 : 80;

    setTradingMode(nextMode);
    setMinConfidence(nextConfidence);
    setProposal(null);
    riskDirtyRef.current = false;

    try {
      await updateMT5RiskConfig({
        demo_only: demoOnly,
        trading_mode: nextMode,
        training_mode: trainingMode,
        max_risk_pct: maxRiskPct,
        max_lot_size: maxLotSize,
        max_open_positions: 2,
        max_spread_points: nextSpread,
        min_confidence: nextConfidence,
      });
      setActionBanner({
        type: 'ok',
        text:
          purpose === 'train'
            ? `🧠 Switched to Train AI (Active Data-Collection Scalp Mode, Min Confidence ${Math.round(nextConfidence * 100)}% ≤ 50%).`
            : `🛡️ Switched to Trade Mode (Anti-Chop & Caution Memory ON, Min Confidence ${Math.round(nextConfidence * 100)}%).`,
      });
      refreshStatus();
    } catch (e: any) {
      setActionBanner({ type: 'err', text: e?.message || 'Failed to switch Trade / Train AI mode' });
    }
  };

  const handleSaveRisk = async () => {
    setSavingRisk(true);
    try {
      await updateMT5RiskConfig({
        demo_only: demoOnly,
        trading_mode: tradingMode,
        training_mode: trainingMode,
        max_risk_pct: maxRiskPct,
        max_lot_size: maxLotSize,
        max_open_positions: 2,
        max_spread_points: tradingMode === 'scalp' ? 50 : 80,
        min_confidence: minConfidence,
      });
      riskDirtyRef.current = false;
      setActionBanner({ type: 'ok', text: 'Risk Guard limits updated.' });
      refreshStatus();
    } catch (e: any) {
      setActionBanner({ type: 'err', text: e.message || 'Failed to save risk config' });
    } finally {
      setSavingRisk(false);
    }
  };

  const handleAskGemini = async () => {
    setAnalyzing(true);
    setActionBanner(null);
    try {
      const savedKey = typeof window !== 'undefined' ? localStorage.getItem('llm_key_gemini') || undefined : undefined;
      const res = await runGeminiMT5Trade({
        model: 'gemini-3.5-flash-lite',
        api_key: savedKey,
        auto_execute: false,
        trading_mode: tradingMode,
        current_price: currentPrice || undefined,
        timeframe: tradingMode === 'scalp' ? 'M1' : timeframe,
        market_regime: prediction?.market_regime,
        model_e_direction: prediction?.direction,
        model_e_confidence: prediction?.confidence,
        recent_candles: candles.slice(-8),
      });
      setProposal(res.proposal);
    } catch (e: any) {
      setActionBanner({ type: 'err', text: e.message || 'Gemini analysis failed' });
    } finally {
      setAnalyzing(false);
    }
  };

  const handleExecuteProposal = async () => {
    if (!proposal || (proposal.action !== 'BUY' && proposal.action !== 'SELL')) return;
    setExecuting(true);
    setActionBanner(null);
    try {
      const res = await executeMT5Order({
        direction: proposal.action,
        stop_loss: proposal.stop_loss,
        take_profit: proposal.take_profit,
        volume: proposal.suggested_lots,
        comment: `Gemini ${Math.round((proposal.confidence || 0) * 100)}%`,
      });
      if (res.success) {
        setActionBanner({
          type: 'ok',
          text: `MT5 Demo Order Filled: ${res.direction} ${res.volume} ${res.symbol} @ $${res.price} (Ticket #${res.ticket})`,
        });
        refreshStatus();
      } else {
        setActionBanner({ type: 'err', text: res.error || 'Order rejected' });
      }
    } catch (e: any) {
      setActionBanner({ type: 'err', text: e.message || 'Execution error' });
    } finally {
      setExecuting(false);
    }
  };

  const handleCloseTicket = async (ticket: number, accountId?: string | null) => {
    try {
      const res = await closeMT5Position(ticket, accountId);
      if (res.success) {
        setActionBanner({ type: 'ok', text: `Closed Ticket #${ticket} at $${res.closed_price}` });
        refreshStatus();
      } else {
        setActionBanner({ type: 'err', text: res.error || 'Close failed' });
      }
    } catch (e: any) {
      setActionBanner({ type: 'err', text: e.message });
    }
  };

  const handleAIReviewPositions = async () => {
    setReviewingPositions(true);
    setActionBanner(null);
    try {
      const savedKey = typeof window !== 'undefined' ? localStorage.getItem('llm_key_gemini') || undefined : undefined;
      const res = await manageMT5PositionsWithGemini({
        model: 'gemini-3.5-flash-lite',
        api_key: savedKey,
        auto_execute: true,
        trading_mode: tradingMode,
      });
      const decisions = res.decisions || [];
      if (decisions.length === 0) {
        setActionBanner({ type: 'ok', text: res.message || 'No open positions to review.' });
      } else {
        const closedCount = decisions.filter((d: any) => d.closed).length;
        const summary = decisions.map((d: any) => `#${d.ticket}: ${d.action} (${d.reason})`).join(' | ');
        setActionBanner({
          type: 'ok',
          text: `AI Position Review (${res.model})${closedCount > 0 ? ` — Closed ${closedCount} trade(s)` : ''}: ${summary}`,
        });
        refreshStatus();
      }
    } catch (e: any) {
      setActionBanner({ type: 'err', text: e.message || 'AI position review failed' });
    } finally {
      setReviewingPositions(false);
    }
  };

  const handleAddAccount = async () => {
    if (!accLogin.trim() || !accServer.trim()) {
      setActionBanner({ type: 'err', text: 'Login ID and Broker Server are required.' });
      return;
    }
    setSavingAcc(true);
    try {
      await addMT5Account({
        label: accLabel.trim() || `MT5 #${accLogin.trim()}`,
        login: Number(accLogin.trim()),
        password: accPassword,
        server: accServer.trim(),
        terminal_path: accPath.trim() || undefined,
        enabled: true,
      });
      setAccLabel('');
      setAccLogin('');
      setAccPassword('');
      setAccServer('');
      setAccPath('');
      setActionBanner({ type: 'ok', text: 'MT5 account added for multi-account execution!' });
      refreshStatus();
    } catch (e: any) {
      setActionBanner({ type: 'err', text: e.message || 'Failed to add account' });
    } finally {
      setSavingAcc(false);
    }
  };

  const handleToggleAccount = async (id: string, enabled: boolean) => {
    await toggleMT5Account(id, enabled);
    refreshStatus();
  };

  const handleDeleteAccount = async (id: string) => {
    await deleteMT5Account(id);
    refreshStatus();
  };

  if (loading && !status) {
    return (
      <div className="bg-dark-900 border border-dark-700 rounded-xl p-8 flex items-center justify-center">
        <Activity className="w-6 h-6 text-gold-400 animate-spin mr-2" />
        <span className="text-sm text-gray-300 font-mono">Checking MetaTrader 5 Bridge...</span>
      </div>
    );
  }

  const acct = status?.account;
  const tick = status?.symbol_tick;
  const positions = status?.open_positions || [];

  return (
    <div className="space-y-4 max-w-6xl mx-auto">
      {/* Banner */}
      {actionBanner && (
        <div
          className={`p-3 rounded-xl border text-xs font-mono flex items-center justify-between ${
            actionBanner.type === 'ok'
              ? 'bg-emerald-950/40 border-emerald-500/40 text-emerald-300'
              : 'bg-red-950/40 border-red-500/40 text-red-300'
          }`}
        >
          <div className="flex items-center space-x-2">
            {actionBanner.type === 'ok' ? (
              <CheckCircle2 className="w-4 h-4 text-emerald-400 shrink-0" />
            ) : (
              <XCircle className="w-4 h-4 text-red-400 shrink-0" />
            )}
            <span>{actionBanner.text}</span>
          </div>
          <button onClick={() => setActionBanner(null)} className="text-gray-400 hover:text-white px-2">
            ✕
          </button>
        </div>
      )}

      {/* Top Grid: Connection + Account Metrics */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
        {/* MT5 Connection Card */}
        <div className="lg:col-span-5 bg-dark-900 border border-dark-700 rounded-xl p-5 space-y-4">
          <div className="flex items-center justify-between border-b border-dark-700 pb-3">
            <div className="flex items-center space-x-2">
              <Plug className="w-5 h-5 text-gold-400" />
              <div>
                <h2 className="text-xs font-bold uppercase tracking-wider text-white">
                  MetaTrader 5 Desktop Bridge
                </h2>
                <span className="text-[10px] text-gray-400 font-mono">
                  Demo-First Safety Lock Enabled
                </span>
              </div>
            </div>
            <span
              className={`text-[10px] font-mono font-bold px-2.5 py-0.5 rounded-full border ${
                status?.connected
                  ? 'bg-emerald-950/60 border-emerald-500/40 text-emerald-300'
                  : 'bg-amber-950/60 border-amber-500/40 text-amber-300'
              }`}
            >
              {status?.connected ? '● CONNECTED' : '○ DISCONNECTED'}
            </span>
          </div>

          {!status?.connected ? (
            <div className="space-y-3 text-xs">
              <div className="bg-dark-850 border border-dark-750 rounded-lg p-3 space-y-1.5 text-[11px] text-gray-300">
                <p className="font-bold text-gold-400">Quick Demo Setup (Windows):</p>
                <ol className="list-decimal list-inside space-y-1">
                  <li>Open <strong>MetaTrader 5 Desktop</strong> on this PC and log into your <strong>Demo Account</strong>.</li>
                  <li>Click <strong>Algo Trading</strong> in MT5&apos;s top toolbar so it turns <strong>green</strong>.</li>
                  <li>Click <strong>Connect to Open MT5 Terminal</strong> below (credentials optional if already logged in).</li>
                </ol>
              </div>

              <div className="grid grid-cols-2 gap-2">
                <input
                  type="text"
                  value={login}
                  onChange={(e) => setLogin(e.target.value)}
                  placeholder="Demo Login ID (optional)"
                  className="bg-dark-800 border border-dark-700 rounded-lg px-3 py-2 text-xs font-mono text-white placeholder-gray-500"
                />
                <input
                  type="password"
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  placeholder="Password (optional)"
                  className="bg-dark-800 border border-dark-700 rounded-lg px-3 py-2 text-xs font-mono text-white placeholder-gray-500"
                />
              </div>
              <div className="grid grid-cols-2 gap-2">
                <input
                  type="text"
                  value={server}
                  onChange={(e) => setServer(e.target.value)}
                  placeholder="Broker Server (optional)"
                  className="bg-dark-800 border border-dark-700 rounded-lg px-3 py-2 text-xs font-mono text-white placeholder-gray-500"
                />
                <input
                  type="text"
                  value={terminalPath}
                  onChange={(e) => setTerminalPath(e.target.value)}
                  placeholder="terminal64.exe path (optional)"
                  className="bg-dark-800 border border-dark-700 rounded-lg px-3 py-2 text-xs font-mono text-white placeholder-gray-500"
                />
              </div>

              {status?.error && (
                <div className="p-2.5 rounded-lg bg-red-950/30 border border-red-500/40 text-[11px] text-red-300 font-mono">
                  {status.error}
                </div>
              )}

              <button
                onClick={handleConnect}
                disabled={connecting}
                className="w-full py-2.5 rounded-lg bg-gold-500 hover:bg-gold-400 text-black font-bold text-xs uppercase tracking-wider flex items-center justify-center space-x-2 transition"
              >
                <Plug className={`w-4 h-4 ${connecting ? 'animate-spin' : ''}`} />
                <span>{connecting ? 'Connecting to MT5...' : 'Connect to Open MT5 Terminal'}</span>
              </button>
            </div>
          ) : (
            <div className="space-y-3 text-xs">
              <div className="grid grid-cols-2 gap-2.5">
                <div className="bg-dark-850 border border-dark-750 rounded-lg p-3">
                  <span className="text-[10px] text-gray-400 block uppercase">Account Mode</span>
                  <span className={`text-sm font-mono font-bold ${acct?.is_demo ? 'text-emerald-400' : 'text-red-400'}`}>
                    {acct?.trade_mode} #{acct?.login}
                  </span>
                  <span className="text-[10px] text-gray-400 block truncate">{acct?.server}</span>
                </div>

                <div className="bg-dark-850 border border-dark-750 rounded-lg p-3">
                  <span className="text-[10px] text-gray-400 block uppercase">Balance / Equity</span>
                  <span className="text-sm font-mono font-bold text-white">
                    ${acct?.balance.toLocaleString()}
                  </span>
                  <span className="text-[10px] text-gray-400 block font-mono">
                    Eq: ${acct?.equity.toLocaleString()} ({acct && acct.profit >= 0 ? '+' : ''}${acct?.profit.toFixed(2)})
                  </span>
                </div>

                <div className="bg-dark-850 border border-dark-750 rounded-lg p-3">
                  <div className="flex items-center justify-between mb-1">
                    <span className="text-[10px] text-gray-400 uppercase">Broker Quote</span>
                    <select
                      value={status?.active_instrument || 'XAUUSD'}
                      onChange={async (e) => {
                        const inst = e.target.value;
                        const s = await setMT5Instrument(inst);
                        setStatus((prev) => (prev ? { ...prev, ...s } : s));
                        setActionBanner({ type: 'ok', text: `Switched MT5 trading symbol to ${inst}.` });
                      }}
                      className="bg-dark-900 border border-dark-700 rounded px-1.5 py-0.5 text-[10px] font-mono text-gold-300"
                    >
                      <option value="XAUUSD">XAUUSD (Gold)</option>
                      <option value="EURUSD">EURUSD</option>
                      <option value="BTCUSD">BTCUSD</option>
                    </select>
                  </div>
                  <span className="text-sm font-mono font-bold text-gold-400">
                    {tick ? `${tick.symbol} ${tick.bid.toFixed(tick.digits === 5 ? 5 : 2)}` : 'Symbol Not Found'}
                  </span>
                  <span className="text-[10px] text-gray-400 block font-mono">
                    {tick ? `Ask: ${tick.ask.toFixed(tick.digits === 5 ? 5 : 2)} • Spread: ${tick.spread_points} pts` : 'Check Market Watch'}
                  </span>
                </div>

                <div className="bg-dark-850 border border-dark-750 rounded-lg p-3">
                  <span className="text-[10px] text-gray-400 block uppercase">MT5 Algo Trading</span>
                  <span className={`text-sm font-mono font-bold ${status.algo_trading_enabled ? 'text-emerald-400' : 'text-amber-400'}`}>
                    {status.algo_trading_enabled ? 'ENABLED' : 'DISABLED'}
                  </span>
                  <span className="text-[10px] text-gray-400 block">
                    {status.algo_trading_enabled ? 'Ready for orders' : 'Enable in MT5 toolbar'}
                  </span>
                </div>
              </div>

              {(status?.accounts && status.accounts.length > 0) && (
                <div className="bg-dark-850 border border-dark-750 rounded-lg p-3 space-y-2">
                  <div className="flex items-center justify-between">
                    <span className="text-[10px] text-gray-400 uppercase font-mono">
                      Accounts ({status.accounts.filter((a) => a.enabled).length}/{status.accounts.length} Active)
                    </span>
                  </div>
                  <div className="space-y-1.5 max-h-40 overflow-y-auto">
                    {status.accounts.map((acc) => {
                      const isPrimary = acct?.login === acc.login;
                      return (
                        <div
                          key={acc.id}
                          className="flex items-center justify-between gap-2 px-2.5 py-1.5 rounded bg-dark-900 border border-dark-800 text-[11px] font-mono"
                        >
                          <div className="min-w-0">
                            <div className="flex items-center space-x-1.5">
                              <span className={`w-2 h-2 rounded-full ${acc.enabled ? 'bg-emerald-400' : 'bg-gray-600'}`} />
                              <span className="text-white font-bold truncate">#{acc.login}</span>
                              {isPrimary && (
                                <span className="text-[9px] px-1.5 py-0.2 rounded bg-blue-500/20 text-blue-300 border border-blue-500/30">
                                  MAIN
                                </span>
                              )}
                              {acc.last_balance != null && (
                                <span className="text-gray-400">${acc.last_balance.toFixed(2)}</span>
                              )}
                            </div>
                            <div className="text-[10px] text-gray-500 truncate">{acc.server}</div>
                          </div>
                          <div className="flex items-center space-x-1.5 shrink-0">
                            {!isPrimary && acc.terminal_path && (
                              <button
                                onClick={async () => {
                                  setConnecting(true);
                                  try {
                                    await connectMT5({ terminal_path: acc.terminal_path || undefined });
                                    await refreshStatus();
                                  } finally {
                                    setConnecting(false);
                                  }
                                }}
                                className="px-2 py-1 rounded bg-blue-600/20 hover:bg-blue-600/40 border border-blue-500/40 text-blue-300 text-[10px]"
                              >
                                Focus
                              </button>
                            )}
                            <button
                              onClick={async () => {
                                await toggleMT5Account(acc.id, !acc.enabled);
                                if (isPrimary && acc.enabled) {
                                  await handleDisconnect();
                                } else {
                                  await refreshStatus();
                                }
                              }}
                              className={`px-2 py-1 rounded border text-[10px] ${
                                acc.enabled
                                  ? 'bg-red-950/60 hover:bg-red-900 border-red-500/40 text-red-300'
                                  : 'bg-emerald-950/60 hover:bg-emerald-900 border-emerald-500/40 text-emerald-300'
                              }`}
                            >
                              {acc.enabled ? 'Disconnect' : 'Connect'}
                            </button>
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </div>
              )}

              <button
                onClick={handleDisconnect}
                className="w-full py-2 rounded-lg bg-dark-800 hover:bg-dark-750 border border-dark-700 text-gray-300 text-xs font-mono flex items-center justify-center space-x-1.5"
              >
                <Power className="w-3.5 h-3.5" />
                <span>Disconnect All MT5</span>
              </button>
            </div>
          )}
        </div>

        {/* Gemini Trade Copilot & Risk Guard */}
        <div className="lg:col-span-7 bg-dark-900 border border-dark-700 rounded-xl p-5 space-y-4">
          <div className="flex items-center justify-between border-b border-dark-700 pb-3">
            <div className="flex items-center space-x-2">
              <Bot className="w-5 h-5 text-blue-400" />
              <div>
                <h2 className="text-xs font-bold uppercase tracking-wider text-white">
                  Gemini MT5 Trade Copilot & Risk Guard
                </h2>
                <span className="text-[10px] text-gray-400 font-mono">
                  Gemini-3.5-Flash • Mandatory SL & Lot Clamping
                </span>
              </div>
            </div>

            <div className="flex items-center space-x-2">
              <select
                value={aiIntervalSec}
                disabled={autoTrade}
                onChange={(e) => setAiIntervalSec(Number(e.target.value))}
                title="Gemini AI analysis interval (Auto-Breakeven always runs every 5s)"
                className="bg-dark-850 border border-dark-700 rounded-lg px-2 py-1.5 text-xs font-mono text-gray-200 disabled:opacity-50"
              >
                <option value={15}>AI: 15s</option>
                <option value={20}>AI: 20s</option>
                <option value={30}>AI: 30s</option>
                <option value={60}>AI: 60s</option>
              </select>
              <label className="flex items-center space-x-2 text-xs font-mono cursor-pointer bg-dark-850 px-3 py-1.5 rounded-lg border border-dark-700">
                <input
                  type="checkbox"
                  checked={autoTrade}
                  disabled={!status?.connected}
                  onChange={(e) => handleToggleAutoTrade(e.target.checked)}
                  className="rounded bg-dark-750 border-dark-600 text-emerald-500"
                />
                <span className={autoTrade ? 'text-emerald-400 font-bold' : 'text-gray-400'}>
                  {autoTrade
                    ? tradingMode === 'scalp'
                      ? `⚡ 1m Scalp ON (5s BE / ${aiIntervalSec}s AI)`
                      : `● Standard ON (5s BE / ${aiIntervalSec}s AI)`
                    : 'Autonomous AI OFF'}
                </span>
              </label>
            </div>
          </div>

          {/* Active Trading Pair Toggle (1 Pair at a Time) */}
          <div className="grid grid-cols-3 gap-2 p-1 bg-dark-850 border border-dark-750 rounded-xl">
            {([
              { id: 'XAUUSD', label: 'XAUUSD (Gold)' },
              { id: 'EURUSD', label: 'EURUSD (Euro)' },
              { id: 'BTCUSD', label: 'BTCUSD (Bitcoin)' },
            ] as const).map((pair) => {
              const active = (status?.active_instrument || 'XAUUSD') === pair.id;
              return (
                <button
                  key={pair.id}
                  onClick={async () => {
                    const s = await setMT5Instrument(pair.id);
                    setStatus((prev) => (prev ? { ...prev, ...s } : s));
                    fetchMT5Journal(false, 12, pair.id).then(setJournal).catch(() => {});
                    setActionBanner({ type: 'ok', text: `Active trading pair switched to ${pair.label}.` });
                  }}
                  className={`py-2 px-3 rounded-lg text-xs font-mono font-bold transition ${
                    active
                      ? 'bg-blue-600/25 text-blue-200 border border-blue-500/50 shadow-sm'
                      : 'text-gray-400 hover:text-gray-200'
                  }`}
                >
                  {pair.label}
                </button>
              );
            })}
          </div>

          {/* Strategy Mode Selector (Standard vs Gemini AI Scalp) */}
          <div className="grid grid-cols-2 gap-2 p-1 bg-dark-850 border border-dark-750 rounded-xl">
            <button
              onClick={() => handleModeSwitch('standard')}
              className={`py-2 px-3 rounded-lg text-xs font-mono font-bold flex items-center justify-center space-x-2 transition ${
                tradingMode === 'standard'
                  ? 'bg-dark-700 text-gold-400 border border-gold-500/40 shadow-sm'
                  : 'text-gray-400 hover:text-gray-200'
              }`}
            >
              <Shield className="w-3.5 h-3.5" />
              <span>🎯 Standard Intraday (M5/M15 • 60s)</span>
            </button>
            <button
              onClick={() => handleModeSwitch('scalp')}
              className={`py-2 px-3 rounded-lg text-xs font-mono font-bold flex items-center justify-center space-x-2 transition ${
                tradingMode === 'scalp'
                  ? 'bg-amber-500/20 text-amber-300 border border-amber-500/50 shadow-sm'
                  : 'text-gray-400 hover:text-gray-200'
              }`}
            >
              <Zap className="w-3.5 h-3.5" />
              <span>⚡ 1m Scalp Mode (M1 • 20s)</span>
            </button>
          </div>

          {/* Live Trade vs Train AI Mode Toggle */}
          <div className="grid grid-cols-2 gap-2 p-1 bg-dark-850 border border-dark-750 rounded-xl">
            <button
              onClick={async () => {
                setTrainingMode(false);
                await updateMT5RiskConfig({
                  demo_only: demoOnly,
                  trading_mode: tradingMode,
                  training_mode: false,
                  max_risk_pct: maxRiskPct,
                  max_lot_size: maxLotSize,
                  max_open_positions: 2,
                  max_spread_points: tradingMode === 'scalp' ? 50 : 80,
                  min_confidence: minConfidence,
                });
                setActionBanner({ type: 'ok', text: '🎯 Live Trade Mode (Strict Anti-Chop & Loss Guard) enabled.' });
                refreshStatus();
              }}
              className={`py-1.5 px-3 rounded-lg text-xs font-mono font-bold transition ${
                !trainingMode
                  ? 'bg-emerald-500/20 text-emerald-300 border border-emerald-500/50 shadow-sm'
                  : 'text-gray-400 hover:text-gray-200'
              }`}
            >
              🎯 Trade Mode (Strict)
            </button>
            <button
              onClick={async () => {
                setTrainingMode(true);
                await updateMT5RiskConfig({
                  demo_only: demoOnly,
                  trading_mode: tradingMode,
                  training_mode: true,
                  max_risk_pct: maxRiskPct,
                  max_lot_size: maxLotSize,
                  max_open_positions: 2,
                  max_spread_points: tradingMode === 'scalp' ? 50 : 80,
                  min_confidence: minConfidence,
                });
                setActionBanner({ type: 'ok', text: '🧪 Train AI Mode (High-Frequency Data Collection) enabled.' });
                refreshStatus();
              }}
              className={`py-1.5 px-3 rounded-lg text-xs font-mono font-bold transition ${
                trainingMode
                  ? 'bg-purple-500/25 text-purple-200 border border-purple-500/50 shadow-sm'
                  : 'text-gray-400 hover:text-gray-200'
              }`}
            >
              🧪 Train AI Mode (More Trades)
            </button>
          </div>

          {/* Trade vs Train AI (Active Data-Collection Scalp Mode) Toggle */}
          <div className="grid grid-cols-2 gap-2 p-1 bg-dark-850 border border-dark-750 rounded-xl">
            <button
              onClick={() => handlePurposeSwitch('trade')}
              className={`py-2 px-3 rounded-lg text-xs font-mono font-bold flex items-center justify-center space-x-2 transition ${
                !isDataCollectionActive
                  ? 'bg-emerald-500/20 text-emerald-300 border border-emerald-500/50 shadow-sm'
                  : 'text-gray-400 hover:text-gray-200'
              }`}
              title="Trade with Anti-Chop Filter & Caution Memory (Min Confidence > 50%)"
            >
              <ShieldCheck className="w-3.5 h-3.5" />
              <span>🛡️ Trade Mode (Conf &gt; 50%)</span>
            </button>
            <button
              onClick={() => handlePurposeSwitch('train')}
              className={`py-2 px-3 rounded-lg text-xs font-mono font-bold flex items-center justify-center space-x-2 transition ${
                isDataCollectionActive
                  ? 'bg-purple-500/20 text-purple-300 border border-purple-500/50 shadow-sm'
                  : 'text-gray-400 hover:text-gray-200'
              }`}
              title="Enable Active Data-Collection Scalp Mode (Min Confidence ≤ 50%) to collect AI training trades"
            >
              <Bot className="w-3.5 h-3.5" />
              <span>🧠 Train AI: Data-Collection Scalp (Conf ≤ 50%)</span>
            </button>
          </div>

          {/* Risk Guard Settings Row */}
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-xs">
            <div className="bg-dark-850 border border-dark-750 rounded-lg p-2.5">
              <label className="text-[10px] text-gray-400 block uppercase mb-1">Risk / Trade (%)</label>
              <input
                type="number"
                step="0.1"
                min="0.1"
                max="5"
                value={maxRiskPct}
                onChange={(e) => setMaxRiskPct(Number(e.target.value))}
                className="w-full bg-dark-800 border border-dark-700 rounded px-2 py-1 font-mono text-white"
              />
            </div>
            <div className="bg-dark-850 border border-dark-750 rounded-lg p-2.5">
              <label className="text-[10px] text-gray-400 block uppercase mb-1">Max Lot Size</label>
              <input
                type="number"
                step="0.01"
                min="0.01"
                max="1.0"
                value={maxLotSize}
                onChange={(e) => setMaxLotSize(Number(e.target.value))}
                className="w-full bg-dark-800 border border-dark-700 rounded px-2 py-1 font-mono text-white"
              />
            </div>
            <div className="bg-dark-850 border border-dark-750 rounded-lg p-2.5">
              <label className="text-[10px] text-gray-400 block uppercase mb-1">Min Confidence</label>
              <input
                type="number"
                step="0.05"
                min="0.30"
                max="0.95"
                value={minConfidence}
                onChange={(e) => {
                  riskDirtyRef.current = true;
                  setMinConfidence(Number(e.target.value));
                }}
                className="w-full bg-dark-800 border border-dark-700 rounded px-2 py-1 font-mono text-white"
              />
            </div>
            <div className="bg-dark-850 border border-dark-750 rounded-lg p-2.5 flex flex-col justify-between">
              <label className="flex items-center space-x-1.5 text-[10px] text-emerald-400 font-bold uppercase cursor-pointer">
                <input
                  type="checkbox"
                  checked={demoOnly}
                  onChange={(e) => setDemoOnly(e.target.checked)}
                  className="rounded bg-dark-750 border-dark-600 text-emerald-500"
                />
                <span>Demo-Only Lock</span>
              </label>
              <button
                onClick={handleSaveRisk}
                disabled={savingRisk}
                className="w-full py-1 rounded bg-dark-750 hover:bg-dark-700 text-gold-300 font-mono text-[11px] border border-dark-600"
              >
                {savingRisk ? 'Saving...' : 'Save Guard'}
              </button>
            </div>
          </div>

          {/* Action Buttons */}
          <div className="flex flex-col sm:flex-row gap-2.5">
            <button
              onClick={handleAskGemini}
              disabled={analyzing}
              className="flex-1 py-2.5 px-4 rounded-lg bg-blue-600 hover:bg-blue-500 text-white font-bold text-xs uppercase tracking-wider flex items-center justify-center space-x-2 transition"
            >
              <RefreshCw className={`w-4 h-4 ${analyzing ? 'animate-spin' : ''}`} />
              <span>{analyzing ? 'Gemini Analyzing Market...' : '🤖 Ask Gemini for Trade Proposal'}</span>
            </button>

            <button
              onClick={handleExecuteProposal}
              disabled={executing || !status?.connected || !proposal || (proposal.action !== 'BUY' && proposal.action !== 'SELL')}
              className="flex-1 py-2.5 px-4 rounded-lg bg-emerald-600 hover:bg-emerald-500 disabled:bg-dark-800 disabled:text-gray-500 text-white font-bold text-xs uppercase tracking-wider flex items-center justify-center space-x-2 transition"
            >
              <Zap className="w-4 h-4" />
              <span>
                {executing
                  ? 'Sending to MT5...'
                  : proposal && (proposal.action === 'BUY' || proposal.action === 'SELL')
                  ? `Execute ${proposal.action} ${proposal.suggested_lots} lots on MT5 Demo`
                  : 'Awaiting BUY / SELL Proposal'}
              </span>
            </button>
          </div>

          {/* Backend Autonomous AI Execution Log */}
          {status?.auto_trader && (status.auto_trader.running || status.auto_trader.logs.length > 0) && (
            <div className="bg-dark-950 border border-emerald-500/30 rounded-xl p-3 space-y-2 text-[11px] font-mono">
              <div className="flex items-center justify-between text-emerald-300 border-b border-dark-800 pb-1.5">
                <span className="flex items-center space-x-2 font-bold">
                  <Activity className={`w-3.5 h-3.5 ${status.auto_trader.running ? 'text-emerald-400 animate-pulse' : 'text-gray-400'}`} />
                  <span>
                    {status.auto_trader.running
                      ? `AUTONOMOUS AI RUNNING (${status.auto_trader.trading_mode.toUpperCase()} • ${status.auto_trader.interval_seconds}s)`
                      : 'AUTONOMOUS AI LOG (STOPPED)'}
                  </span>
                </span>
                <span className="text-gray-400">
                  Opened: <strong className="text-white">{status.auto_trader.trades_executed}</strong> • AI Closed: <strong className="text-gold-300">{status.auto_trader.trades_closed || 0}</strong>
                </span>
              </div>
              <div className="max-h-32 overflow-y-auto space-y-1">
                {status.auto_trader.logs.slice(0, 8).map((log, i) => (
                  <div
                    key={i}
                    className={`${
                      log.type === 'trade'
                        ? 'text-emerald-300 font-bold'
                        : log.type === 'error' || log.type === 'warn'
                        ? 'text-amber-300'
                        : 'text-gray-400'
                    }`}
                  >
                    <span className="text-gray-500">[{log.time}]</span> {log.message}
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* Persistent AI Trade Memory & Journal */}
          <div className="bg-dark-850 border border-dark-700 rounded-xl p-4 space-y-3 text-xs">
            <div className="flex items-center justify-between flex-wrap gap-2">
              <div className="flex items-center space-x-2">
                <Bot className="w-4 h-4 text-purple-400" />
                <span className="font-mono font-bold text-gray-200 uppercase">
                  AI Trade Memory &amp; Journal ({status?.active_instrument || 'XAUUSD'})
                </span>
                <span className="text-[10px] px-2 py-0.5 rounded bg-purple-500/15 text-purple-300 border border-purple-500/30 font-mono">
                  Per-Pair Storage • Fed to Gemini
                </span>
              </div>
              <button
                onClick={async () => {
                  setSyncingJournal(true);
                  try {
                    const j = await fetchMT5Journal(true, 12, status?.active_instrument || 'XAUUSD');
                    setJournal(j);
                  } finally {
                    setSyncingJournal(false);
                  }
                }}
                disabled={syncingJournal}
                className="flex items-center space-x-1 px-2.5 py-1 rounded bg-dark-800 hover:bg-dark-700 border border-dark-600 text-gray-300 font-mono text-[11px] disabled:opacity-50"
              >
                <RefreshCw className={`w-3 h-3 ${syncingJournal ? 'animate-spin' : ''}`} />
                <span>Sync MT5 Deals</span>
              </button>
            </div>

            {journal && journal.total_trades > 0 ? (
              <>
                <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 font-mono">
                  <div className="bg-dark-900 border border-dark-700/80 rounded-lg p-2.5">
                    <div className="text-[10px] text-gray-500">CLOSED / TOTAL</div>
                    <div className="text-sm font-bold text-white">
                      {journal.closed_trades} / {journal.total_trades}
                    </div>
                  </div>
                  <div className="bg-dark-900 border border-dark-700/80 rounded-lg p-2.5">
                    <div className="text-[10px] text-gray-500">WIN RATE</div>
                    <div className={`text-sm font-bold ${journal.win_rate >= 50 ? 'text-emerald-400' : 'text-amber-300'}`}>
                      {journal.win_rate}% ({journal.wins}W/{journal.losses}L)
                    </div>
                  </div>
                  <div className="bg-dark-900 border border-dark-700/80 rounded-lg p-2.5">
                    <div className="text-[10px] text-gray-500">NET P&amp;L</div>
                    <div className={`text-sm font-bold ${journal.total_pnl >= 0 ? 'text-emerald-400' : 'text-rose-400'}`}>
                      {journal.total_pnl >= 0 ? '+' : ''}${journal.total_pnl.toFixed(2)}
                    </div>
                  </div>
                  <div className="bg-dark-900 border border-dark-700/80 rounded-lg p-2.5">
                    <div className="text-[10px] text-gray-500">PROFIT FACTOR</div>
                    <div className="text-sm font-bold text-blue-300">{journal.profit_factor}</div>
                  </div>
                </div>

                <div className="max-h-36 overflow-y-auto space-y-1 font-mono text-[11px]">
                  {journal.recent_trades.slice(0, 8).map((t) => (
                    <div
                      key={t.id}
                      className="flex items-center justify-between gap-2 px-2.5 py-1.5 rounded bg-dark-900/80 border border-dark-800"
                    >
                      <div className="flex items-center space-x-2 min-w-0">
                        <span
                          className={`px-1.5 py-0.5 rounded text-[10px] font-bold ${
                            t.direction === 'BUY'
                              ? 'bg-emerald-500/15 text-emerald-300'
                              : 'bg-rose-500/15 text-rose-300'
                          }`}
                        >
                          {t.direction}
                        </span>
                        <span className="text-gray-400 truncate">
                          #{t.ticket} ({t.account_label}) @ {t.entry_price.toFixed((t.symbol || '').includes('EURUSD') ? 5 : 2)}
                        </span>
                        <span className="text-gray-500 truncate hidden md:inline">— {t.reason}</span>
                      </div>
                      <span
                        className={`shrink-0 font-bold ${
                          t.status === 'OPEN'
                            ? 'text-blue-300'
                            : (t.profit || 0) >= 0
                            ? 'text-emerald-400'
                            : 'text-rose-400'
                        }`}
                      >
                        {t.status === 'OPEN'
                          ? 'OPEN'
                          : `${(t.profit || 0) >= 0 ? '+' : ''}$${(t.profit || 0).toFixed(2)}`}
                      </span>
                    </div>
                  ))}
                </div>
              </>
            ) : (
              <div className="text-gray-500 font-mono text-[11px]">
                No trades recorded yet. Every AI trade opened or closed will be saved here and fed into Gemini&apos;s prompt memory.
              </div>
            )}
          </div>

          {proposal && (
            <div className="bg-dark-850 border border-blue-500/30 rounded-xl p-4 space-y-2.5 text-xs">
              <div className="flex items-center justify-between">
                <span className="font-mono font-bold text-blue-300 uppercase flex items-center space-x-2">
                  {proposal.action === 'BUY' ? (
                    <TrendingUp className="w-4 h-4 text-bull-400" />
                  ) : proposal.action === 'SELL' ? (
                    <TrendingDown className="w-4 h-4 text-bear-400" />
                  ) : (
                    <Shield className="w-4 h-4 text-gray-400" />
                  )}
                  <span>
                    Gemini Decision: {proposal.action} ({Math.round((proposal.confidence || 0) * 100)}% Confidence)
                  </span>
                </span>
                <span className="font-mono text-gray-400">
                  Safe Size: <strong className="text-white">{proposal.suggested_lots} lots</strong>
                </span>
              </div>

              <div className="grid grid-cols-3 gap-2 font-mono text-center">
                <div className="bg-dark-900 p-2 rounded border border-dark-750">
                  <span className="text-[10px] text-gray-400 block">Reference</span>
                  <span className="text-gold-400 font-bold">${proposal.reference_price?.toFixed(2)}</span>
                </div>
                <div className="bg-dark-900 p-2 rounded border border-dark-750">
                  <span className="text-[10px] text-bear-400 block">Stop Loss</span>
                  <span className="text-bear-400 font-bold">${proposal.stop_loss?.toFixed(2)}</span>
                </div>
                <div className="bg-dark-900 p-2 rounded border border-dark-750">
                  <span className="text-[10px] text-bull-400 block">Take Profit</span>
                  <span className="text-bull-400 font-bold">${proposal.take_profit?.toFixed(2)}</span>
                </div>
              </div>

              {proposal.sizing && (
                <div className="bg-dark-900/90 border border-dark-750 rounded-lg px-3 py-2 text-[11px] font-mono text-gray-300 flex flex-wrap items-center justify-between gap-2">
                  <span>
                    Balance: <strong className="text-white">${proposal.sizing.balance?.toLocaleString()}</strong>
                  </span>
                  <span>
                    Conf Scale: <strong className="text-blue-300">{proposal.sizing.confidence_multiplier}x</strong>
                  </span>
                  <span>
                    Risk: <strong className="text-amber-300">${proposal.sizing.risk_usd?.toFixed(2)} ({proposal.sizing.effective_risk_pct}%)</strong>
                  </span>
                  <span>
                    Auto Lot: <strong className="text-emerald-400">{proposal.sizing.lot_size} lots</strong>
                  </span>
                </div>
              )}

              <p className="text-gray-300 text-[11px] leading-relaxed">{proposal.reason}</p>
            </div>
          )}
        </div>
      </div>

      {/* Open MT5 Positions Table */}
      <div className="bg-dark-900 border border-dark-700 rounded-xl p-5 space-y-3">
        <div className="flex items-center justify-between flex-wrap gap-2">
          <h3 className="text-xs font-bold uppercase tracking-wider text-white flex items-center space-x-2">
            <ShieldCheck className="w-4 h-4 text-emerald-400" />
            <span>Open MT5 Positions ({positions.length})</span>
            <span className="text-[10px] bg-emerald-950/60 border border-emerald-500/30 text-emerald-300 px-2 py-0.5 rounded-full font-mono">
              AI Auto-Close Enabled
            </span>
          </h3>
          <div className="flex items-center space-x-2">
            {positions.length > 0 && (
              <button
                onClick={handleAIReviewPositions}
                disabled={reviewingPositions}
                className="text-[11px] bg-blue-600/20 hover:bg-blue-600/40 border border-blue-500/40 text-blue-300 px-2.5 py-1 rounded-lg font-mono flex items-center space-x-1 transition"
              >
                <Bot className={`w-3.5 h-3.5 ${reviewingPositions ? 'animate-spin' : ''}`} />
                <span>{reviewingPositions ? 'AI Reviewing...' : 'AI Review & Auto-Close'}</span>
              </button>
            )}
            <button
              onClick={refreshStatus}
              className="text-[11px] text-gray-400 hover:text-white font-mono flex items-center space-x-1"
            >
              <RefreshCw className="w-3 h-3" />
              <span>Refresh</span>
            </button>
          </div>
        </div>

        {positions.length === 0 ? (
          <p className="text-xs text-gray-400 font-mono py-4 text-center">
            No open positions on MT5{status?.connected ? '' : ' (connect MT5 terminal above to view live trades)'}.
          </p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-xs font-mono text-left">
              <thead className="text-[10px] text-gray-400 uppercase border-b border-dark-700">
                <tr>
                  <th className="py-2 pr-3">Ticket</th>
                  <th className="py-2 pr-3">Symbol</th>
                  <th className="py-2 pr-3">Side</th>
                  <th className="py-2 pr-3">Lots</th>
                  <th className="py-2 pr-3">Entry</th>
                  <th className="py-2 pr-3">Current</th>
                  <th className="py-2 pr-3">SL / TP</th>
                  <th className="py-2 pr-3">Profit</th>
                  <th className="py-2 text-right">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-dark-800">
                {positions.map((pos) => (
                  <tr key={`${pos.account_id || 'main'}-${pos.ticket}`} className="text-gray-200">
                    <td className="py-2 pr-3">
                      <div>#{pos.ticket}</div>
                      {pos.account_label && (
                        <div className="text-[10px] text-gray-400">{pos.account_label}</div>
                      )}
                    </td>
                    <td className="py-2 pr-3 font-bold">{pos.symbol}</td>
                    <td className={`py-2 pr-3 font-bold ${pos.type === 'BUY' ? 'text-bull-400' : 'text-bear-400'}`}>
                      {pos.type}
                    </td>
                    <td className="py-2 pr-3">{pos.volume}</td>
                    <td className="py-2 pr-3">${pos.price_open.toFixed(2)}</td>
                    <td className="py-2 pr-3">${pos.price_current.toFixed(2)}</td>
                    <td className="py-2 pr-3 text-[11px]">
                      ${pos.sl.toFixed(2)} / ${pos.tp.toFixed(2)}
                    </td>
                    <td className={`py-2 pr-3 font-bold ${pos.profit >= 0 ? 'text-emerald-400' : 'text-red-400'}`}>
                      {pos.profit >= 0 ? '+' : ''}${pos.profit.toFixed(2)}
                    </td>
                    <td className="py-2 text-right">
                      <button
                        onClick={() => handleCloseTicket(pos.ticket, pos.account_id)}
                        className="px-2.5 py-1 rounded bg-red-950/60 hover:bg-red-900 border border-red-500/40 text-red-300 text-[11px]"
                      >
                        Close
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {/* Multi-Account Broadcast Manager */}
      <div className="bg-dark-900 border border-dark-700 rounded-xl p-5 space-y-4">
        <div className="flex items-center justify-between flex-wrap gap-2 border-b border-dark-700 pb-3">
          <div>
            <h3 className="text-xs font-bold uppercase tracking-wider text-white flex items-center space-x-2">
              <Plug className="w-4 h-4 text-gold-400" />
              <span>Multi-Account Broadcast Manager</span>
            </h3>
            <span className="text-[11px] text-gray-400 font-mono">
              Add multiple MT5 Demo accounts to broadcast Gemini trades &amp; auto-close across all enabled accounts with per-account lot sizing.
            </span>
          </div>
          <span className="text-[10px] font-mono font-bold px-2.5 py-1 rounded-full bg-dark-850 border border-dark-700 text-gold-300">
            {(status?.accounts || []).filter((a) => a.enabled).length > 0
              ? `⚡ Parallel Broadcast: ${status?.connected ? 'Main + ' : ''}${(status?.accounts || []).filter((a) => a.enabled).length} Account(s)`
              : 'Single Active Terminal Mode'}
          </span>
        </div>

        {/* Add Account Form */}
        <div className="grid grid-cols-1 sm:grid-cols-6 gap-2 text-xs">
          <input
            type="text"
            value={accLabel}
            onChange={(e) => setAccLabel(e.target.value)}
            placeholder="Label (e.g. Exness Demo 2)"
            className="bg-dark-800 border border-dark-700 rounded-lg px-2.5 py-2 font-mono text-white placeholder-gray-500"
          />
          <input
            type="text"
            value={accLogin}
            onChange={(e) => setAccLogin(e.target.value)}
            placeholder="Login ID"
            className="bg-dark-800 border border-dark-700 rounded-lg px-2.5 py-2 font-mono text-white placeholder-gray-500"
          />
          <input
            type="password"
            value={accPassword}
            onChange={(e) => setAccPassword(e.target.value)}
            placeholder="Password"
            className="bg-dark-800 border border-dark-700 rounded-lg px-2.5 py-2 font-mono text-white placeholder-gray-500"
          />
          <input
            type="text"
            value={accServer}
            onChange={(e) => setAccServer(e.target.value)}
            placeholder="Server (e.g. Exness-MT5Trial6)"
            className="bg-dark-800 border border-dark-700 rounded-lg px-2.5 py-2 font-mono text-white placeholder-gray-500"
          />
          <input
            type="text"
            value={accPath}
            onChange={(e) => setAccPath(e.target.value)}
            placeholder="terminal64.exe path (optional)"
            className="bg-dark-800 border border-dark-700 rounded-lg px-2.5 py-2 font-mono text-white placeholder-gray-500"
          />
          <button
            onClick={handleAddAccount}
            disabled={savingAcc}
            className="bg-gold-500 hover:bg-gold-400 text-black font-bold rounded-lg px-3 py-2 text-xs uppercase tracking-wider transition"
          >
            {savingAcc ? 'Saving...' : '+ Add Account'}
          </button>
        </div>

        {/* Saved Accounts List */}
        {(status?.accounts || []).length > 0 && (
          <div className="space-y-2">
            {(status?.accounts || []).map((acc) => (
              <div
                key={acc.id}
                className="bg-dark-850 border border-dark-750 rounded-lg px-3.5 py-2.5 flex flex-wrap items-center justify-between gap-2 text-xs font-mono"
              >
                <div className="flex items-center space-x-3">
                  <input
                    type="checkbox"
                    checked={acc.enabled}
                    onChange={(e) => handleToggleAccount(acc.id, e.target.checked)}
                    className="rounded bg-dark-750 border-dark-600 text-emerald-500"
                  />
                  <div>
                    <span className="font-bold text-white">{acc.label}</span>
                    <span className="text-gray-400 ml-2">#{acc.login} @ {acc.server}</span>
                    {acc.last_trade_mode && (
                      <span className={`ml-2 text-[10px] px-1.5 py-0.2 rounded ${acc.last_trade_mode === 'DEMO' ? 'bg-emerald-950 text-emerald-300' : 'bg-red-950 text-red-300'}`}>
                        {acc.last_trade_mode}
                      </span>
                    )}
                  </div>
                </div>
                <div className="flex items-center space-x-3">
                  {acc.last_balance !== null && acc.last_balance !== undefined && (
                    <span className="text-gold-300">Bal: ${acc.last_balance.toLocaleString()}</span>
                  )}
                  {acc.last_status && (
                    <span className={`text-[10px] ${acc.last_status === 'OK' ? 'text-emerald-400' : 'text-amber-300'}`}>
                      {acc.last_status}
                    </span>
                  )}
                  <button
                    onClick={() => handleDeleteAccount(acc.id)}
                    className="text-red-400 hover:text-red-300 text-[11px] px-2 py-0.5 rounded bg-red-950/40 border border-red-500/30"
                  >
                    Remove
                  </button>
                </div>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
