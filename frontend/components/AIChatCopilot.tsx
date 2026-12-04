'use client';

import React, { useState, useEffect, useRef } from 'react';
import {
  LLMModelItem,
  ChatMessageItem,
  ChartContextPayload,
  fetchChatModels,
  fetchProviderStatus,
  sendChatMessage,
  verifyGeminiKey,
  PredictionResponse,
  MarketFeaturesResponse,
  Candle,
} from '../lib/api';
import {
  Bot,
  Brain,
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Copy,
  Key,
  RefreshCw,
  Send,
  Sparkles,
  Target,
  Trash2,
  User,
  Zap,
  Info,
  X,
  AlertCircle,
} from 'lucide-react';

interface AIChatCopilotProps {
  currentPrice?: number;
  timeframe?: string;
  prediction?: PredictionResponse | null;
  features?: MarketFeaturesResponse | null;
  candles?: Candle[];
  compact?: boolean;
}

const QUICK_PROMPTS = [
  {
    label: '📊 Analyze Current Chart',
    prompt:
      'Analyze current Gold (XAUUSD) market structure, liquidity sweeps, order blocks, and provide an institutional execution plan with entry range, SL, and TP targets.',
  },
  {
    label: '🎯 Validate Current AI Setup',
    prompt:
      'Is the current AI trade setup valid or invalidated? Verify front-run targets, swing structure integrity, and risk-reward payoff.',
  },
  {
    label: '🛡️ Calculate Lot Size (1% Risk)',
    prompt:
      'Calculate exact lot size and dollar risk for a $10,000 account risking 1.0% ($100 budget) based on current stop loss distance.',
  },
  {
    label: '🔍 Multi-Timeframe Confluence',
    prompt:
      'Assess multi-timeframe alignment across M5, M15, and H1 for Gold. Are higher timeframe institutional levels aligning with current intraday momentum?',
  },
];

export default function AIChatCopilot({
  currentPrice = 3565.4,
  timeframe = 'M5',
  prediction,
  features,
  candles = [],
  compact = false,
}: AIChatCopilotProps) {
  const [models, setModels] = useState<LLMModelItem[]>([]);
  const [selectedModelId, setSelectedModelId] = useState<string>('gemini-3.5-flash');
  const [selectedProvider, setSelectedProvider] = useState<string>('gemini');
  const [includeChartContext, setIncludeChartContext] = useState<boolean>(true);

  const [messages, setMessages] = useState<ChatMessageItem[]>([
    {
      role: 'assistant',
      content:
        '👋 Welcome to your **Google Gemini AI Trading Copilot**.\n\n' +
        'I can analyze live **Gold (XAUUSD)** price action, evaluate Smart Money Concepts (SMC), calculate position sizing, and answer any question using **Google Gemini**.\n\n' +
        '👉 Click **🔑 Add Gemini Key** above to connect your free Google AI Studio key, or click **"📊 Analyze Current Chart"** below!',
      timestamp: new Date().toLocaleTimeString(),
    },
  ]);

  const [inputValue, setInputValue] = useState('');
  const [loading, setLoading] = useState(false);
  const [showKeyModal, setShowKeyModal] = useState(false);
  const [copiedIndex, setCopiedIndex] = useState<number | null>(null);
  const [expandedReasoning, setExpandedReasoning] = useState<Record<number, boolean>>({});

  // Google Gemini API Key & verification state
  const [geminiKey, setGeminiKey] = useState<string>('');
  const [verifyingKey, setVerifyingKey] = useState<boolean>(false);
  const [verifyResult, setVerifyResult] = useState<{ valid: boolean; message: string } | null>(null);
  const [serverHasGeminiKey, setServerHasGeminiKey] = useState<boolean>(false);

  const messagesEndRef = useRef<HTMLDivElement>(null);

  // Load saved Gemini API key from localStorage (and clean up any legacy keys)
  useEffect(() => {
    if (typeof window !== 'undefined') {
      const saved = localStorage.getItem('llm_key_gemini') || '';
      setGeminiKey(saved);
    }
  }, []);

  // Fetch Gemini model catalog & server status
  useEffect(() => {
    const init = async () => {
      try {
        const [mList, sStatus] = await Promise.all([
          fetchChatModels().catch(() => []),
          fetchProviderStatus().catch(() => ({} as Record<string, any>)),
        ]);
        if (mList.length > 0) {
          setModels(mList);
          const def = mList.find((m) => m.is_default) || mList[0];
          setSelectedModelId(def.id);
          setSelectedProvider(def.provider);
        }
        setServerHasGeminiKey(Boolean(sStatus?.gemini));
      } catch (err) {
        console.error('Error fetching Gemini models:', err);
      }
    };
    init();
  }, []);

  // Auto-scroll chat
  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, loading]);

  const handleModelChange = (modelId: string) => {
    setSelectedModelId(modelId);
    const m = models.find((x) => x.id === modelId);
    if (m) {
      setSelectedProvider(m.provider);
    } else if (modelId === 'local-model-e') {
      setSelectedProvider('local');
    } else {
      setSelectedProvider('gemini');
    }
  };

  const handleSaveKeyLocal = (val: string) => {
    const trimmed = val.trim();
    setGeminiKey(trimmed);
    setVerifyResult(null);
    if (typeof window !== 'undefined') {
      localStorage.setItem('llm_key_gemini', trimmed);
    }
  };

  const handleVerifyAndSaveKey = async () => {
    if (!geminiKey.trim()) {
      setVerifyResult({ valid: false, message: 'Please paste your Google Gemini API key first.' });
      return;
    }
    setVerifyingKey(true);
    setVerifyResult(null);
    try {
      const res = await verifyGeminiKey(geminiKey.trim());
      setVerifyResult({ valid: res.valid, message: res.message });
      if (res.valid) {
        if (typeof window !== 'undefined') {
          localStorage.setItem('llm_key_gemini', geminiKey.trim());
        }
        // If Google returned available models and our current model isn't in them, keep curated or add discovered
        if (res.available_models && res.available_models.length > 0) {
          setModels((prev) => {
            const existingIds = new Set(prev.map((p) => p.id));
            const extras: LLMModelItem[] = res.available_models
              .filter((id) => !existingIds.has(id) && !id.includes('embedding') && !id.includes('imagen'))
              .slice(0, 6)
              .map((id) => ({
                id,
                name: id,
                provider: 'gemini' as const,
                provider_name: 'Google Gemini',
                description: 'Verified Google Gemini model available for your API key.',
                strengths: ['Verified available'],
                has_reasoning: id.includes('2.5') || id.includes('3') || id.includes('thinking'),
                context_window: '1M tokens',
                pricing: 'Gemini API',
                is_default: false,
              }));
            return [...prev.filter((p) => p.provider === 'gemini'), ...extras, ...prev.filter((p) => p.provider === 'local')];
          });
        }
      }
    } catch (err: any) {
      setVerifyResult({ valid: false, message: err.message || 'Verification failed.' });
    } finally {
      setVerifyingKey(false);
    }
  };

  const currentSelectedModel = models.find((m) => m.id === selectedModelId);
  const isKeyConnected = Boolean(geminiKey.trim()) || serverHasGeminiKey || selectedProvider === 'local';

  // Build live chart context payload
  const buildChartContext = (): ChartContextPayload => {
    const effPrice = currentPrice || prediction?.trigger_price || 3565.0;
    const latestC = candles.length > 0 ? candles[candles.length - 1] : null;

    return {
      instrument: 'XAUUSD',
      timeframe: timeframe,
      current_price: effPrice,
      candle_high: latestC?.high || effPrice,
      candle_low: latestC?.low || effPrice,
      atr_14: 3.85,
      rsi_14: 46.5,
      market_regime: prediction?.market_regime || 'Ranging',
      signal_status: prediction?.signal_status || 'PENDING_TRIGGER',
      direction: prediction?.direction || 'SELL',
      confidence: prediction?.confidence || 0.62,
      entry_range_low: prediction?.entry_range_low,
      entry_range_high: prediction?.entry_range_high,
      trigger_price: prediction?.trigger_price || prediction?.entry_reference_price,
      stop_loss: prediction?.stop_loss_reference,
      take_profit_1: prediction?.take_profit_reference,
      take_profit_2: prediction?.take_profit_2,
      setup_validity: prediction?.setup_validity || 'VALID',
      validity_reason: prediction?.validity_reason || 'Structure intact, targets unmitigated.',
      recent_candles: candles.slice(-5),
      macro_news_safe: true,
    };
  };

  const handleSend = async (textToSend?: string) => {
    const q = (textToSend || inputValue).trim();
    if (!q || loading) return;

    const userMsg: ChatMessageItem = {
      role: 'user',
      content: q,
      timestamp: new Date().toLocaleTimeString(),
    };

    const newThread = [...messages, userMsg];
    setMessages(newThread);
    setInputValue('');
    setLoading(true);

    try {
      const chartCtx = includeChartContext ? buildChartContext() : undefined;

      const res = await sendChatMessage({
        messages: newThread.map((m) => ({ role: m.role, content: m.content })),
        provider: selectedProvider,
        model: selectedModelId,
        api_key: geminiKey.trim() || undefined,
        chart_context: chartCtx,
        temperature: 0.4,
      });

      const assistantMsg: ChatMessageItem = {
        role: 'assistant',
        content: res.content,
        reasoning_content: res.reasoning_content || undefined,
        timestamp: new Date().toLocaleTimeString(),
      };

      setMessages((prev) => [...prev, assistantMsg]);

      if (res.reasoning_content) {
        setExpandedReasoning((prev) => ({ ...prev, [newThread.length]: true }));
      }
    } catch (err: any) {
      setMessages((prev) => [
        ...prev,
        {
          role: 'assistant',
          content: `⚠️ **Google Gemini Error:** ${
            err.message || 'Unknown network error'
          }\n\nPlease check your Google Gemini API key via 🔑 **Add Gemini Key**, or switch to **Local Model E Quant Engine (Offline)**.`,
          timestamp: new Date().toLocaleTimeString(),
        },
      ]);
    } finally {
      setLoading(false);
    }
  };

  const handleCopy = (text: string, idx: number) => {
    navigator.clipboard.writeText(text);
    setCopiedIndex(idx);
    setTimeout(() => setCopiedIndex(null), 2000);
  };

  const clearChat = () => {
    setMessages([
      {
        role: 'assistant',
        content: '💬 Chat history cleared. Ready for your next Google Gemini query or live chart analysis!',
        timestamp: new Date().toLocaleTimeString(),
      },
    ]);
  };

  const geminiModels = models.filter((m) => m.provider === 'gemini');

  return (
    <div
      className={`flex flex-col bg-dark-900 border border-dark-700 rounded-xl shadow-2xl overflow-hidden ${
        compact ? 'h-[640px]' : 'h-[calc(100vh-175px)] min-h-[640px]'
      }`}
    >
      {/* ========================================================================= */}
      {/* Header Bar */}
      {/* ========================================================================= */}
      <div className="bg-dark-850 border-b border-dark-700 px-4 py-2.5 flex items-center justify-between shrink-0">
        <div className="flex items-center space-x-3">
          <div className="w-8 h-8 rounded-lg bg-blue-500/15 border border-blue-500/30 flex items-center justify-center">
            <Sparkles className="w-4 h-4 text-blue-400" />
          </div>
          <div>
            <div className="flex items-center space-x-2">
              <h2 className="text-xs font-bold uppercase tracking-wider text-white">
                Google Gemini Copilot
              </h2>
              <span className="text-[10px] bg-blue-500/15 border border-blue-500/30 text-blue-300 font-mono px-1.5 py-0.2 rounded font-semibold">
                Gemini API
              </span>
            </div>
            <span className="text-[10px] text-gray-400 block font-mono">
              Live Chart Analysis • SMC • Risk Management
            </span>
          </div>
        </div>

        {/* Model Selector & Gemini API Key Settings */}
        <div className="flex items-center space-x-2">
          <div className="relative">
            <select
              value={selectedModelId}
              onChange={(e) => handleModelChange(e.target.value)}
              className="bg-dark-800 border border-dark-700 text-blue-300 text-xs rounded-lg px-2.5 py-1.5 font-mono font-semibold focus:outline-none focus:border-blue-500 cursor-pointer pr-7"
            >
              <optgroup label="🔵 Google Gemini Models">
                {geminiModels.length > 0 ? (
                  geminiModels.map((m) => (
                    <option key={m.id} value={m.id}>
                      {m.name}
                    </option>
                  ))
                ) : (
                  <>
                    <option value="gemini-3.5-flash">Gemini 3.5 Flash</option>
                    <option value="gemini-3.5-flash-lite">Gemini 3.5 Flash-Lite</option>
                    <option value="gemini-3-flash-preview">Gemini 3 Flash Preview</option>
                  </>
                )}
              </optgroup>
              <optgroup label="⚡ Built-in Offline Quant Engine">
                <option value="local-model-e">Local Model E Quant Engine (Offline)</option>
              </optgroup>
            </select>
          </div>

          <button
            onClick={() => setShowKeyModal(true)}
            title="Configure Google Gemini API Key"
            className={`flex items-center space-x-1.5 px-2.5 py-1.5 text-xs rounded-lg border transition font-mono ${
              isKeyConnected
                ? 'bg-emerald-950/40 border-emerald-500/40 text-emerald-300 hover:bg-emerald-900/50'
                : 'bg-amber-950/40 border-amber-500/40 text-amber-300 hover:bg-amber-900/50 animate-pulse'
            }`}
          >
            <Key className="w-3.5 h-3.5" />
            <span className="hidden sm:inline">
              {isKeyConnected ? 'Gemini Connected' : 'Add Gemini Key'}
            </span>
          </button>

          <button
            onClick={clearChat}
            title="Clear Chat History"
            className="p-1.5 text-gray-400 hover:text-white rounded-lg hover:bg-dark-750 transition"
          >
            <Trash2 className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>

      {/* ========================================================================= */}
      {/* Live Chart Status & One-Click Analysis Banner */}
      {/* ========================================================================= */}
      <div className="bg-dark-850/60 border-b border-dark-750 px-4 py-2 flex flex-wrap items-center justify-between gap-2 shrink-0">
        <div className="flex items-center space-x-2 text-xs font-mono">
          <span className="flex items-center space-x-1.5 text-emerald-400">
            <span className="w-2 h-2 rounded-full bg-emerald-400 animate-pulse" />
            <span className="font-bold">LIVE SNAPSHOT:</span>
          </span>
          <span className="text-white font-bold">${currentPrice > 0 ? currentPrice.toFixed(2) : '3,565.40'}</span>
          <span className="text-gray-400">({timeframe})</span>
          {prediction && (
            <span
              className={`px-1.5 py-0.2 rounded text-[10px] font-bold ${
                prediction.direction === 'BUY'
                  ? 'bg-bull-500/20 text-bull-400'
                  : prediction.direction === 'SELL'
                  ? 'bg-bear-500/20 text-bear-400'
                  : 'bg-gray-700/30 text-gray-400'
              }`}
            >
              {prediction.direction} ({Math.round((prediction.confidence || 0) * 100)}%)
            </span>
          )}
          {prediction?.setup_validity && (
            <span
              className={`text-[10px] px-1.5 py-0.2 rounded font-bold ${
                prediction.setup_validity === 'VALID'
                  ? 'bg-emerald-950 border border-emerald-500/40 text-emerald-300'
                  : prediction.setup_validity === 'TRIGGERED'
                  ? 'bg-cyan-950 border border-cyan-500/40 text-cyan-300'
                  : 'bg-red-950 border border-red-500/40 text-red-300'
              }`}
            >
              {prediction.setup_validity}
            </span>
          )}
        </div>

        <div className="flex items-center space-x-2">
          <label className="flex items-center space-x-1.5 text-[11px] text-gray-300 cursor-pointer select-none">
            <input
              type="checkbox"
              checked={includeChartContext}
              onChange={(e) => setIncludeChartContext(e.target.checked)}
              className="rounded bg-dark-750 border-dark-600 text-blue-500 focus:ring-0"
            />
            <span>Feed Live Chart Context</span>
          </label>

          <button
            onClick={() =>
              handleSend(
                'Analyze current Gold (XAUUSD) market structure, order blocks, fair value gaps, and recommend an execution plan with entry, invalidation, and profit targets.'
              )
            }
            disabled={loading}
            className="flex items-center space-x-1.5 bg-gradient-to-r from-gold-600 to-gold-500 hover:from-gold-500 hover:to-gold-400 text-black px-3 py-1 rounded-lg text-xs font-bold font-mono shadow-md shadow-gold-500/20 active:scale-95 transition"
          >
            <Zap className="w-3.5 h-3.5 fill-black" />
            <span>📊 Analyze Current Chart</span>
          </button>
        </div>
      </div>

      {/* ========================================================================= */}
      {/* Quick Prompt Chips */}
      {/* ========================================================================= */}
      <div className="bg-dark-900/90 border-b border-dark-800 px-4 py-2 flex items-center space-x-2 overflow-x-auto shrink-0">
        <span className="text-[10px] uppercase font-bold text-gray-400 font-mono tracking-wider shrink-0 flex items-center gap-1">
          <Target className="w-3 h-3 text-gold-400" />
          Quick Actions:
        </span>
        {QUICK_PROMPTS.map((qp, i) => (
          <button
            key={i}
            onClick={() => handleSend(qp.prompt)}
            disabled={loading}
            className="text-[11px] bg-dark-800 hover:bg-dark-750 text-gray-300 hover:text-white px-2.5 py-1 rounded-full border border-dark-700 whitespace-nowrap transition active:scale-95 shrink-0"
          >
            {qp.label}
          </button>
        ))}
      </div>

      {/* ========================================================================= */}
      {/* Chat Thread Messages */}
      {/* ========================================================================= */}
      <div className="flex-1 overflow-y-auto p-4 space-y-4">
        {messages.map((msg, idx) => {
          const isUser = msg.role === 'user';
          return (
            <div
              key={idx}
              className={`flex flex-col ${isUser ? 'items-end' : 'items-start'} space-y-1.5`}
            >
              <div className="flex items-center space-x-2 text-[10px] text-gray-400 px-1 font-mono">
                {isUser ? (
                  <>
                    <span>You</span>
                    <span>•</span>
                    <span>{msg.timestamp}</span>
                    <div className="w-5 h-5 rounded-full bg-gold-500/20 text-gold-400 flex items-center justify-center">
                      <User className="w-3 h-3" />
                    </div>
                  </>
                ) : (
                  <>
                    <div className="w-5 h-5 rounded-full bg-blue-500/20 text-blue-400 flex items-center justify-center">
                      <Bot className="w-3 h-3" />
                    </div>
                    <span className="font-bold text-gray-300">
                      {currentSelectedModel?.name || 'Google Gemini'}
                    </span>
                    <span>•</span>
                    <span>{msg.timestamp}</span>
                  </>
                )}
              </div>

              <div
                className={`max-w-[90%] sm:max-w-[85%] rounded-2xl p-4 text-xs leading-relaxed border shadow-md relative group ${
                  isUser
                    ? 'bg-gold-600/10 border-gold-500/30 text-gold-100 rounded-tr-sm'
                    : 'bg-dark-850 border-dark-700 text-gray-200 rounded-tl-sm'
                }`}
              >
                {/* Gemini Thinking Process Accordion (when available) */}
                {!isUser && msg.reasoning_content && (
                  <div className="mb-3 rounded-lg border border-blue-500/40 bg-blue-950/20 overflow-hidden">
                    <button
                      onClick={() =>
                        setExpandedReasoning((prev) => ({
                          ...prev,
                          [idx]: !prev[idx],
                        }))
                      }
                      className="w-full px-3 py-2 flex items-center justify-between text-left text-[11px] font-mono font-bold text-blue-300 hover:bg-blue-900/30 transition"
                    >
                      <span className="flex items-center space-x-2">
                        <Brain className="w-3.5 h-3.5 text-blue-400 animate-pulse" />
                        <span>
                          🧠 {currentSelectedModel?.name || 'Gemini'} Thinking Process
                        </span>
                      </span>
                      {expandedReasoning[idx] ? (
                        <ChevronDown className="w-3.5 h-3.5" />
                      ) : (
                        <ChevronRight className="w-3.5 h-3.5" />
                      )}
                    </button>

                    {expandedReasoning[idx] && (
                      <div className="p-3 bg-dark-900/80 border-t border-blue-500/30 text-[11px] text-gray-300 font-mono whitespace-pre-wrap leading-relaxed max-h-60 overflow-y-auto">
                        {msg.reasoning_content}
                      </div>
                    )}
                  </div>
                )}

                <div className="whitespace-pre-wrap font-sans space-y-2">{msg.content}</div>

                <button
                  onClick={() => handleCopy(msg.content, idx)}
                  title="Copy to clipboard"
                  className="absolute top-2 right-2 opacity-0 group-hover:opacity-100 p-1 text-gray-400 hover:text-white rounded bg-dark-800 border border-dark-700 transition"
                >
                  {copiedIndex === idx ? (
                    <Check className="w-3 h-3 text-emerald-400" />
                  ) : (
                    <Copy className="w-3 h-3" />
                  )}
                </button>
              </div>
            </div>
          );
        })}

        {loading && (
          <div className="flex items-start space-x-2">
            <div className="w-6 h-6 rounded-full bg-blue-500/20 text-blue-400 flex items-center justify-center shrink-0">
              <Bot className="w-3.5 h-3.5 animate-spin" />
            </div>
            <div className="bg-dark-850 border border-dark-700 rounded-2xl rounded-tl-sm p-4 text-xs text-gray-400 flex items-center space-x-2">
              <RefreshCw className="w-4 h-4 animate-spin text-blue-400" />
              <span className="font-mono">
                {currentSelectedModel?.name || 'Google Gemini'} is analyzing live Gold chart data...
              </span>
            </div>
          </div>
        )}

        <div ref={messagesEndRef} />
      </div>

      {/* ========================================================================= */}
      {/* Input Bar */}
      {/* ========================================================================= */}
      <div className="bg-dark-850 border-t border-dark-700 p-3 shrink-0">
        <form
          onSubmit={(e) => {
            e.preventDefault();
            handleSend();
          }}
          className="flex items-center space-x-2"
        >
          <div className="relative flex-1">
            <input
              type="text"
              value={inputValue}
              onChange={(e) => setInputValue(e.target.value)}
              placeholder={`Ask ${currentSelectedModel?.name || 'Google Gemini'} about Gold structure, levels, or risk...`}
              disabled={loading}
              className="w-full bg-dark-900 border border-dark-700 rounded-xl px-4 py-2.5 text-xs text-white placeholder-gray-500 focus:outline-none focus:border-blue-500 font-sans transition"
            />
          </div>

          <button
            type="submit"
            disabled={loading || !inputValue.trim()}
            className={`p-2.5 rounded-xl font-bold transition flex items-center justify-center ${
              inputValue.trim() && !loading
                ? 'bg-blue-500 hover:bg-blue-400 text-white shadow-lg shadow-blue-500/20 active:scale-95'
                : 'bg-dark-800 text-gray-500 border border-dark-700 cursor-not-allowed'
            }`}
          >
            <Send className="w-4 h-4" />
          </button>
        </form>

        <div className="flex items-center justify-between mt-2 px-1 text-[10px] text-gray-400 font-mono">
          <span>
            Active Model: <strong className="text-blue-300">{selectedModelId}</strong>
          </span>
          <span>Powered by Google Gemini API</span>
        </div>
      </div>

      {/* ========================================================================= */}
      {/* Google Gemini API Key Modal */}
      {/* ========================================================================= */}
      {showKeyModal && (
        <div className="fixed inset-0 z-50 bg-black/80 backdrop-blur-sm flex items-center justify-center p-4">
          <div className="bg-dark-900 border border-dark-700 rounded-2xl w-full max-w-lg p-5 space-y-4 shadow-2xl relative">
            <div className="flex items-center justify-between border-b border-dark-700 pb-3">
              <div className="flex items-center space-x-2">
                <Key className="w-5 h-5 text-blue-400" />
                <h3 className="text-sm font-bold text-white uppercase tracking-wider font-mono">
                  Google Gemini API Key Setup
                </h3>
              </div>
              <button
                onClick={() => setShowKeyModal(false)}
                className="text-gray-400 hover:text-white p-1 rounded-lg"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            <div className="bg-blue-950/30 border border-blue-500/30 rounded-lg p-3 text-xs text-blue-200 space-y-1.5">
              <p className="font-semibold">How to get a free Google Gemini API key (30 seconds):</p>
              <ol className="list-decimal list-inside space-y-1 text-[11px] text-gray-300">
                <li>
                  Open{' '}
                  <a
                    href="https://aistudio.google.com/apikey"
                    target="_blank"
                    rel="noreferrer"
                    className="text-blue-400 underline font-semibold"
                  >
                    aistudio.google.com/apikey
                  </a>{' '}
                  and sign in with Google.
                </li>
                <li>Click <strong>Create API key</strong> and copy it.</li>
                <li>Paste it below and click <strong>Verify & Save</strong>.</li>
              </ol>
            </div>

            <div>
              <label className="text-xs font-mono font-bold text-gray-300 block mb-1.5">
                🔵 Google Gemini API Key
              </label>
              <input
                type="password"
                value={geminiKey}
                onChange={(e) => handleSaveKeyLocal(e.target.value)}
                placeholder="AIzaSy..."
                className="w-full bg-dark-800 border border-dark-700 rounded-lg px-3 py-2 text-xs font-mono text-white placeholder-gray-500 focus:outline-none focus:border-blue-500"
              />
            </div>

            {verifyResult && (
              <div
                className={`p-2.5 rounded-lg border text-xs flex items-start space-x-2 ${
                  verifyResult.valid
                    ? 'bg-emerald-950/40 border-emerald-500/40 text-emerald-300'
                    : 'bg-red-950/40 border-red-500/40 text-red-300'
                }`}
              >
                {verifyResult.valid ? (
                  <CheckCircle2 className="w-4 h-4 text-emerald-400 shrink-0 mt-0.5" />
                ) : (
                  <AlertCircle className="w-4 h-4 text-red-400 shrink-0 mt-0.5" />
                )}
                <span>{verifyResult.message}</span>
              </div>
            )}

            <div className="pt-2 border-t border-dark-700 flex items-center justify-between gap-2">
              <span className="text-[11px] text-gray-400 flex items-center gap-1">
                <Info className="w-3.5 h-3.5 text-blue-400" />
                Stored locally in browser (or set <code className="text-gray-300">GEMINI_API_KEY</code> in <code className="text-gray-300">.env</code>).
              </span>
              <div className="flex items-center space-x-2">
                <button
                  onClick={handleVerifyAndSaveKey}
                  disabled={verifyingKey}
                  className="bg-blue-600 hover:bg-blue-500 text-white px-3 py-1.5 rounded-lg text-xs font-bold font-mono transition disabled:opacity-60"
                >
                  {verifyingKey ? 'Verifying...' : 'Verify & Save'}
                </button>
                <button
                  onClick={() => setShowKeyModal(false)}
                  className="bg-dark-800 hover:bg-dark-700 text-gray-200 px-3 py-1.5 rounded-lg text-xs font-bold font-mono transition border border-dark-700"
                >
                  Close
                </button>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
