"""MetaTrader 5 (MT5) Demo Bridge & Gemini AI Trade Execution Router."""

import asyncio
import json
import os
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
import httpx
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from src.api.routers.chat import _resolve_gemini_api_key
from src.core.logger import get_logger
from src.live.mt5_bridge import SYMBOL_CONFIGS, get_mt5_bridge
from src.live.trade_journal import get_trade_journal

logger = get_logger("api.mt5")
router = APIRouter(prefix="/api/mt5", tags=["MT5 Demo Bridge"])


# ============================================================================
# Backend Autonomous AI Trader State (Runs independently of browser tab)
# ============================================================================

class AutoTraderState:
    def __init__(self) -> None:
        self.running: bool = False
        self.task: Optional[asyncio.Task] = None
        self.trading_mode: str = "scalp"
        self.model: str = "gemini-3.5-flash-lite"
        self.api_key: Optional[str] = None
        self.interval_seconds: int = 20
        self.auto_close_enabled: bool = True
        self.last_check_at: Optional[str] = None
        self.last_action: Optional[str] = None
        self.trades_executed: int = 0
        self.trades_closed: int = 0
        self.prev_open_count: int = 0
        self.logs: List[Dict[str, Any]] = []

    def add_log(self, status_type: str, message: str) -> None:
        entry = {
            "time": datetime.now(timezone.utc).strftime("%H:%M:%S UTC"),
            "type": status_type,
            "message": message,
        }
        self.logs.insert(0, entry)
        self.logs = self.logs[:25]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "running": self.running,
            "trading_mode": self.trading_mode,
            "model": self.model,
            "interval_seconds": self.interval_seconds,
            "auto_close_enabled": self.auto_close_enabled,
            "last_check_at": self.last_check_at,
            "last_action": self.last_action,
            "trades_executed": self.trades_executed,
            "trades_closed": self.trades_closed,
            "logs": self.logs,
        }


_auto_trader = AutoTraderState()


class AutoTraderStartRequest(BaseModel):
    trading_mode: str = "scalp"
    model: str = "gemini-3.5-flash-lite"
    api_key: Optional[str] = None
    interval_seconds: int = Field(default=20, ge=10, le=300)
    auto_close_enabled: bool = True


# ============================================================================
# Schemas
# ============================================================================

class MT5ConnectRequest(BaseModel):
    login: Optional[int] = None
    password: Optional[str] = None
    server: Optional[str] = None
    terminal_path: Optional[str] = None


class MT5RiskConfigRequest(BaseModel):
    demo_only: bool = True
    trading_mode: str = Field(default="standard", description="'standard' or 'scalp'")
    training_mode: bool = False
    max_risk_pct: float = Field(default=1.0, ge=0.1, le=5.0)
    max_lot_size: float = Field(default=0.10, ge=0.01, le=1.0)
    max_open_positions: int = Field(default=2, ge=1, le=5)
    max_spread_points: int = Field(default=500, ge=5, le=2000)
    min_confidence: float = Field(default=0.65, ge=0.30, le=0.95)


class MT5OrderRequest(BaseModel):
    direction: str = Field(..., description="'BUY' or 'SELL'")
    stop_loss: float
    take_profit: float
    volume: Optional[float] = None
    comment: str = "Gemini AI Demo"


class GeminiTradeRequest(BaseModel):
    model: str = "gemini-3.5-flash-lite"
    api_key: Optional[str] = None
    auto_execute: bool = False
    trading_mode: Optional[str] = None
    current_price: Optional[float] = None
    timeframe: str = "M5"
    market_regime: Optional[str] = None
    model_e_direction: Optional[str] = None
    model_e_confidence: Optional[float] = None
    recent_candles: Optional[List[Dict[str, Any]]] = None


# ============================================================================
# Endpoints
# ============================================================================

@router.get("/status")
def mt5_status() -> Dict[str, Any]:
    """Get MT5 connection status, account metrics, symbol tick, open positions across all enabled accounts, accounts list, and autonomous trader state."""
    bridge = get_mt5_bridge()
    state = bridge.get_status()
    if state.get("connected"):
        try:
            state["open_positions"] = bridge.get_all_accounts_positions(allow_switch=False)
        except Exception as exc:
            logger.warning(f"Failed to aggregate multi-account positions: {exc}")
    state["accounts"] = bridge.list_accounts()
    state["auto_trader"] = _auto_trader.to_dict()
    return state


class MT5AccountCreateRequest(BaseModel):
    label: str = Field(..., min_length=1)
    login: int
    password: str = ""
    server: str = Field(..., min_length=1)
    terminal_path: Optional[str] = None
    enabled: bool = True


class MT5AccountToggleRequest(BaseModel):
    enabled: bool


@router.get("/accounts")
def list_mt5_accounts() -> Dict[str, Any]:
    """List saved MT5 account profiles."""
    return {"accounts": get_mt5_bridge().list_accounts()}


@router.post("/accounts")
def add_mt5_account(req: MT5AccountCreateRequest) -> Dict[str, Any]:
    """Add or update an MT5 account profile for multi-account execution."""
    return get_mt5_bridge().add_account(
        label=req.label,
        login=req.login,
        password=req.password,
        server=req.server,
        terminal_path=req.terminal_path,
        enabled=req.enabled,
    )


@router.post("/accounts/{account_id}/toggle")
def toggle_mt5_account(account_id: str, req: MT5AccountToggleRequest) -> Dict[str, Any]:
    """Enable or disable an MT5 account profile."""
    return get_mt5_bridge().toggle_account(account_id, req.enabled)


@router.delete("/accounts/{account_id}")
def delete_mt5_account(account_id: str) -> Dict[str, Any]:
    """Remove an MT5 account profile."""
    return get_mt5_bridge().remove_account(account_id)


class MT5InstrumentRequest(BaseModel):
    instrument: str = "XAUUSD"


@router.post("/instrument")
def set_mt5_instrument(req: MT5InstrumentRequest) -> Dict[str, Any]:
    """Switch active MT5 trading symbol (XAUUSD, EURUSD, BTCUSD)."""
    return get_mt5_bridge().set_instrument(req.instrument)


@router.get("/journal")
def get_mt5_journal(limit: int = 30, sync: bool = True, instrument: Optional[str] = None) -> Dict[str, Any]:
    """Return persistent MT5 trade journal stats, win/loss summary, and recent trades for a specific pair."""
    journal = get_trade_journal()
    bridge = get_mt5_bridge()
    inst = (instrument or getattr(bridge, "_active_instrument", "XAUUSD")).upper().strip()
    if sync:
        try:
            deals = bridge.get_all_accounts_closed_deals(hours=48)
            journal.sync_from_closed_deals(deals)
        except Exception as exc:
            logger.warning(f"Journal deal sync skipped: {exc}")
    return journal.get_summary(instrument=inst, limit=limit)


async def _autonomous_trade_loop() -> None:
    """Background loop: 5s local Auto-Breakeven & deal sync + configurable Gemini AI analysis."""
    logger.info(
        f"Autonomous AI Trader STARTED (mode={_auto_trader.trading_mode}, ai_interval={_auto_trader.interval_seconds}s, breakeven=5s)"
    )
    _auto_trader.add_log(
        "info",
        f"Autonomous AI Trader started ({_auto_trader.trading_mode.upper()} mode • 5s Auto-Breakeven + {_auto_trader.interval_seconds}s AI).",
    )
    last_ai_ts = 0.0
    while _auto_trader.running:
        try:
            bridge = get_mt5_bridge()
            mt5_state = bridge.get_status()
            now_ts = time.time()
            run_ai_cycle = (now_ts - last_ai_ts) >= _auto_trader.interval_seconds

            if not mt5_state.get("connected"):
                if run_ai_cycle:
                    last_ai_ts = now_ts
                    _auto_trader.last_check_at = datetime.now(timezone.utc).strftime("%H:%M:%S UTC")
                    _auto_trader.last_action = "WAITING_MT5"
                    _auto_trader.add_log("warn", "MT5 terminal disconnected — waiting for connection.")
            else:
                all_open = bridge.get_all_accounts_positions()

                # Detect if a trade closed (via TP/SL) since last check -> sync journal
                if len(all_open) < _auto_trader.prev_open_count:
                    try:
                        deals = bridge.get_all_accounts_closed_deals(hours=24)
                        synced = get_trade_journal().sync_from_closed_deals(deals)
                        if synced > 0:
                            _auto_trader.add_log("info", f"Synced {synced} closed trade(s) into AI Trade Memory.")
                    except Exception as sync_exc:
                        logger.warning(f"Failed to sync closed deals: {sync_exc}")
                _auto_trader.prev_open_count = len(all_open)

                # 1. Fast 5s Local Auto-Breakeven Protection (+0.8R -> move SL to Entry ± 15% of R, 0 API calls)
                for p in all_open:
                    sl = float(p.get("sl") or 0.0)
                    entry = float(p.get("price_open") or 0.0)
                    curr = float(p.get("price_current") or 0.0)
                    if sl <= 0 or entry <= 0:
                        continue
                    digits = 5 if entry < 20 else 2
                    if p["type"] == "BUY" and sl < entry:
                        risk = entry - sl
                        if risk > 0 and (curr - entry) >= 0.8 * risk:
                            be_sl = round(entry + (risk * 0.15), digits)
                            m_res = bridge.modify_position_sl(p["ticket"], be_sl, account_id=p.get("account_id"))
                            if m_res.get("success"):
                                _auto_trader.add_log("trade", f"[AUTO-BREAKEVEN] Moved BUY #{p['ticket']} SL to {be_sl:.{digits}f} (+0.8R locked)")
                    elif p["type"] == "SELL" and sl > entry:
                        risk = sl - entry
                        if risk > 0 and (entry - curr) >= 0.8 * risk:
                            be_sl = round(entry - (risk * 0.15), digits)
                            m_res = bridge.modify_position_sl(p["ticket"], be_sl, account_id=p.get("account_id"))
                            if m_res.get("success"):
                                _auto_trader.add_log("trade", f"[AUTO-BREAKEVEN] Moved SELL #{p['ticket']} SL to {be_sl:.{digits}f} (+0.8R locked)")

                if run_ai_cycle:
                    last_ai_ts = now_ts
                    _auto_trader.last_check_at = datetime.now(timezone.utc).strftime("%H:%M:%S UTC")

                    # 2. Manage & optionally auto-close open positions based on live market view
                    if len(all_open) > 0 and _auto_trader.auto_close_enabled:
                        mgr_res = await gemini_manage_open_positions(
                            GeminiManageRequest(
                                model=_auto_trader.model,
                                api_key=_auto_trader.api_key,
                                auto_execute=True,
                                trading_mode=_auto_trader.trading_mode,
                            )
                        )
                        for d in mgr_res.get("decisions") or []:
                            if d.get("closed"):
                                _auto_trader.trades_closed += 1
                                _auto_trader.last_action = f"CLOSED #{d.get('ticket')}"
                                _auto_trader.add_log(
                                    "trade",
                                    f"[{mgr_res.get('model')}] AI CLOSED #{d.get('ticket')} (P&L ${d.get('profit', 0):+.2f}) — {d.get('reason')}",
                                )

                    # 3. Check for new entry if slot available
                    req = GeminiTradeRequest(
                        model=_auto_trader.model,
                        api_key=_auto_trader.api_key,
                        auto_execute=True,
                        trading_mode=_auto_trader.trading_mode,
                        timeframe="M1" if _auto_trader.trading_mode == "scalp" else "M5",
                    )
                    result = await gemini_analyze_and_trade(req)
                    prop = result.get("proposal") or {}
                    exe = result.get("execution") or {}
                    action = prop.get("action", "HOLD")
                    conf = int((prop.get("confidence") or 0) * 100)
                    used_m = result.get("model", _auto_trader.model)

                    if exe.get("success"):
                        acct_results = exe.get("accounts_results") or [exe]
                        for ar in acct_results:
                            if ar.get("success"):
                                _auto_trader.trades_executed += 1
                                _auto_trader.last_action = f"EXECUTED {ar.get('direction')} #{ar.get('ticket')}"
                                _auto_trader.add_log(
                                    "trade",
                                    f"[{used_m}] [{ar.get('account_label', 'MT5')}] EXECUTED {ar.get('direction')} {ar.get('volume')} {ar.get('symbol')} @ ${ar.get('price')} (SL ${ar.get('sl')}, TP ${ar.get('tp')}) | Ticket #{ar.get('ticket')}",
                                )
                            elif ar.get("error"):
                                _auto_trader.add_log("warn", f"[{ar.get('account_label', 'MT5')}] {ar.get('error')}")
                    elif exe.get("skipped"):
                        _auto_trader.last_action = f"{action} ({conf}%) - Skipped"
                        _auto_trader.add_log(
                            "skip",
                            f"[{used_m}] {action} ({conf}%): {exe.get('reason')}",
                        )
                    elif exe.get("error"):
                        _auto_trader.last_action = "BLOCKED"
                        _auto_trader.add_log("warn", f"Blocked: {exe.get('error')}")
        except Exception as exc:
            logger.warning(f"Autonomous AI Trader cycle error: {exc}")
            _auto_trader.add_log("error", f"Cycle error: {str(exc)[:140]}")

        await asyncio.sleep(5)

    logger.info("Autonomous AI Trader STOPPED.")


@router.post("/auto/start")
async def start_auto_trader(req: AutoTraderStartRequest) -> Dict[str, Any]:
    """Start the backend Autonomous AI Trader loop (runs even if browser tab is closed)."""
    bridge = get_mt5_bridge()
    mode = req.trading_mode.lower().strip()
    if mode not in ("standard", "scalp"):
        mode = "scalp"
    bridge.risk_config.trading_mode = mode

    _auto_trader.trading_mode = mode
    _auto_trader.model = req.model or "gemini-3.5-flash-lite"
    if req.api_key:
        _auto_trader.api_key = req.api_key
    _auto_trader.interval_seconds = req.interval_seconds
    _auto_trader.auto_close_enabled = req.auto_close_enabled

    if not _auto_trader.running:
        _auto_trader.running = True
        _auto_trader.task = asyncio.create_task(_autonomous_trade_loop())

    return {"started": True, "auto_trader": _auto_trader.to_dict()}


@router.post("/auto/stop")
async def stop_auto_trader() -> Dict[str, Any]:
    """Stop the backend Autonomous AI Trader loop."""
    _auto_trader.running = False
    if _auto_trader.task and not _auto_trader.task.done():
        _auto_trader.task.cancel()
    _auto_trader.task = None
    _auto_trader.add_log("info", "Autonomous AI Trader stopped by user.")
    return {"stopped": True, "auto_trader": _auto_trader.to_dict()}


@router.post("/connect")
def mt5_connect(req: MT5ConnectRequest) -> Dict[str, Any]:
    """Connect to the local MT5 Desktop terminal (attaches to open terminal if login omitted)."""
    return get_mt5_bridge().connect(
        login=req.login,
        password=req.password,
        server=req.server,
        terminal_path=req.terminal_path,
    )


@router.post("/disconnect")
def mt5_disconnect() -> Dict[str, Any]:
    """Disconnect from MT5 terminal."""
    return get_mt5_bridge().disconnect()


@router.post("/risk-config")
def update_risk_config(req: MT5RiskConfigRequest) -> Dict[str, Any]:
    """Update Risk Guard limits and trading mode ('standard' or 'scalp') for MT5."""
    bridge = get_mt5_bridge()
    mode = req.trading_mode.lower().strip()
    if mode not in ("standard", "scalp"):
        mode = "standard"
    bridge.risk_config.demo_only = req.demo_only
    bridge.risk_config.trading_mode = mode
    bridge.risk_config.training_mode = req.training_mode
    bridge.risk_config.max_risk_pct = req.max_risk_pct
    bridge.risk_config.max_lot_size = req.max_lot_size
    bridge.risk_config.max_open_positions = req.max_open_positions
    bridge.risk_config.max_spread_points = req.max_spread_points
    bridge.risk_config.min_confidence = req.min_confidence
    return {"updated": True, "risk_config": req.__dict__}


@router.post("/order")
def place_mt5_order(req: MT5OrderRequest) -> Dict[str, Any]:
    """Place a Risk-Guarded BUY or SELL market order on MT5 Demo."""
    return get_mt5_bridge().execute_market_order(
        direction=req.direction,
        stop_loss=req.stop_loss,
        take_profit=req.take_profit,
        volume=req.volume,
        comment=req.comment,
    )


@router.post("/close/{ticket}")
def close_mt5_position(ticket: int, account_id: Optional[str] = None) -> Dict[str, Any]:
    """Close an open MT5 position by ticket (optionally targeting a specific multi-account)."""
    return get_mt5_bridge().close_position_on_account(ticket, account_id=account_id)


def _compute_m1_scalp_indicators(candles: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute institutional M1 scalping metrics (EMA 9/21, RSI 7, ATR 14, 15m Swing Liquidity Sweep)."""
    if not candles or len(candles) < 5:
        return {}

    closes = [float(c.get("close", 0)) for c in candles]
    highs = [float(c.get("high", 0)) for c in candles]
    lows = [float(c.get("low", 0)) for c in candles]
    digits = 5 if closes[-1] < 20 else 2

    def _ema(vals: List[float], period: int) -> float:
        if len(vals) < period:
            return sum(vals) / len(vals)
        k = 2.0 / (period + 1)
        e = sum(vals[:period]) / period
        for v in vals[period:]:
            e = (v * k) + (e * (1.0 - k))
        return round(e, digits)

    # ATR(14) on M1
    atr_period = min(14, len(candles) - 1)
    trs = []
    for i in range(-atr_period, 0):
        tr = max(
            highs[i] - lows[i],
            abs(highs[i] - closes[i - 1]),
            abs(lows[i] - closes[i - 1]),
        )
        trs.append(tr)
    default_atr = 0.0005 if digits == 5 else (50.0 if closes[-1] > 10000 else 1.20)
    atr14 = round(sum(trs) / len(trs), digits) if trs else default_atr

    ema9 = _ema(closes, 9)
    ema21 = _ema(closes, 21)
    ema_diff = ema9 - ema21
    trend_thresh = max(atr14 * 0.15, 10 ** -digits)
    ema_trend = "BULLISH" if ema_diff > trend_thresh else ("BEARISH" if ema_diff < -trend_thresh else "CHOPPY/FLAT")

    # Fast RSI(7) for 1m scalping
    rsi_period = min(7, len(closes) - 1)
    gains, losses = [], []
    for i in range(-rsi_period, 0):
        diff = closes[i] - closes[i - 1]
        gains.append(max(0.0, diff))
        losses.append(max(0.0, -diff))
    avg_g = sum(gains) / rsi_period
    avg_l = sum(losses) / rsi_period
    rsi7 = round(100.0 - (100.0 / (1.0 + (avg_g / avg_l))), 1) if avg_l > 0 else 100.0

    # 15-bar Swing High / Low & Liquidity Sweep detection
    lookback = min(15, len(candles) - 2)
    sweep_signal = "NONE"
    swing_high_15 = round(max(highs[:-1]) if len(highs) > 1 else highs[-1], digits)
    swing_low_15 = round(min(lows[:-1]) if len(lows) > 1 else lows[-1], digits)
    if lookback >= 5:
        prior_high = max(highs[-lookback - 2 : -2])
        prior_low = min(lows[-lookback - 2 : -2])
        swing_high_15 = round(prior_high, digits)
        swing_low_15 = round(prior_low, digits)
        if highs[-1] > prior_high and closes[-1] < prior_high:
            sweep_signal = "BEARISH_SWEEP (Stop-hunt above 15m high rejected)"
        elif lows[-1] < prior_low and closes[-1] > prior_low:
            sweep_signal = "BULLISH_SWEEP (Stop-hunt below 15m low rejected)"

    return {
        "ema9": ema9,
        "ema21": ema21,
        "ema_trend": ema_trend,
        "rsi7": rsi7,
        "atr14": atr14,
        "swing_high_15": swing_high_15,
        "swing_low_15": swing_low_15,
        "sweep_signal": sweep_signal,
    }


class GeminiManageRequest(BaseModel):
    model: str = "gemini-3.5-flash-lite"
    api_key: Optional[str] = None
    auto_execute: bool = True
    trading_mode: Optional[str] = None


@router.post("/gemini-manage")
async def gemini_manage_open_positions(req: GeminiManageRequest) -> Dict[str, Any]:
    """Let Google Gemini review all open MT5 positions and close any trade if structure reversed or profit target is threatened."""
    bridge = get_mt5_bridge()
    mt5_state = bridge.get_status()
    if not mt5_state.get("connected"):
        return {"model": req.model, "decisions": [], "message": "MT5 not connected."}

    open_positions = bridge.get_all_accounts_positions()
    if not open_positions:
        return {"model": req.model, "decisions": [], "message": "No open positions to review."}

    tick = mt5_state.get("symbol_tick") or {}
    live_bid = tick.get("bid") or 0.0
    live_ask = tick.get("ask") or live_bid
    mode = (req.trading_mode or bridge.risk_config.trading_mode or "scalp").lower().strip()

    candles = bridge.get_recent_m1_candles(30)
    if not candles:
        try:
            from src.api.routers.market import fetch_live_realtime_gold_candles
            live_m1 = fetch_live_realtime_gold_candles(timeframe="M1", limit=30)
            if live_m1:
                candles = [{"open": c.open, "high": c.high, "low": c.low, "close": c.close} for c in live_m1]
        except Exception:
            pass

    stats = _compute_m1_scalp_indicators(candles)
    pos_lines = []
    for p in open_positions:
        pos_lines.append(
            f"- Ticket #{p['ticket']}: {p['type']} {p['volume']} {p['symbol']} | Entry=${p['price_open']:.2f} | "
            f"Current=${p['price_current']:.2f} | SL=${p['sl']:.2f} | TP=${p['tp']:.2f} | Floating P&L=${p['profit']:+.2f}"
        )

    stats_str = ""
    if stats:
        stats_str = (
            f"EMA 9 / EMA 21: ${stats['ema9']:.2f} / ${stats['ema21']:.2f} (Trend: {stats['ema_trend']})\n"
            f"RSI(7): {stats['rsi7']} | ATR(14): ${stats['atr14']:.2f} | Sweep: {stats['sweep_signal']}"
        )

    prompt = f"""You are an institutional Gold (XAUUSD) risk & position manager on MT5 ({mode.upper()} mode).
Review each open position below against live market structure and decide whether to HOLD or CLOSE early.

LIVE MARKET:
- Bid / Ask: ${live_bid:.2f} / ${live_ask:.2f}
{stats_str}

OPEN POSITIONS:
{chr(10).join(pos_lines)}

RULES:
1. Return ONLY valid JSON: {{"decisions": [{{"ticket": int, "action": "HOLD"|"CLOSE", "reason": "1 concise sentence"}}]}}
2. Choose "CLOSE" ONLY if:
   - Market structure/EMA 9-21 clearly reversed against the position, OR a strong opposing Liquidity Sweep formed, OR
   - In scalp mode, the trade is in solid profit and hitting RSI(7) extreme (>78 for BUY, <22 for SELL).
3. Otherwise choose "HOLD" and let the SL/TP work (do not panic-close on minor 1-tick noise).
"""

    api_key = _resolve_gemini_api_key(req.api_key)
    used_model = req.model.replace("models/", "").strip()
    decisions: Optional[List[Dict[str, Any]]] = None

    if api_key:
        fallback_chain = []
        for m_cand in [used_model, "gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-3-flash-preview", "gemini-3.5-flash"]:
            if m_cand not in fallback_chain:
                fallback_chain.append(m_cand)

        payload = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.15, "maxOutputTokens": 1024, "responseMimeType": "application/json"},
        }
        async with httpx.AsyncClient(timeout=25.0) as client:
            for cand in fallback_chain:
                try:
                    url = f"https://generativelanguage.googleapis.com/v1beta/models/{cand}:generateContent?key={api_key}"
                    res = await client.post(url, headers={"Content-Type": "application/json"}, json=payload)
                    if res.status_code == 200:
                        data = res.json()
                        raw_txt = "".join(
                            p.get("text", "")
                            for p in (data.get("candidates") or [{}])[0].get("content", {}).get("parts", [])
                            if p.get("thought") is not True
                        )
                        parsed = json.loads(raw_txt)
                        decisions = parsed.get("decisions") or []
                        used_model = cand
                        break
                except Exception:
                    continue

    # Local Quant Reversal Fallback if Gemini unavailable
    if decisions is None:
        used_model = "local-quant-fallback"
        decisions = []
        trend = stats.get("ema_trend", "CHOPPY/FLAT")
        sweep = stats.get("sweep_signal", "NONE")
        for p in open_positions:
            should_close = False
            why = "Structure intact — holding position."
            if p["type"] == "BUY" and (trend == "BEARISH" or "BEARISH_SWEEP" in sweep):
                should_close = True
                why = f"Local Quant Reversal: {trend} / {sweep} against BUY position."
            elif p["type"] == "SELL" and (trend == "BULLISH" or "BULLISH_SWEEP" in sweep):
                should_close = True
                why = f"Local Quant Reversal: {trend} / {sweep} against SELL position."
            decisions.append({
                "ticket": p["ticket"],
                "action": "CLOSE" if should_close else "HOLD",
                "reason": why,
            })

    # Execute CLOSE decisions if auto_execute=True
    pos_map = {p["ticket"]: p for p in open_positions}
    enriched: List[Dict[str, Any]] = []
    for d in decisions:
        tkt = int(d.get("ticket", 0))
        act = str(d.get("action", "HOLD")).upper().strip()
        rsn = str(d.get("reason", ""))
        pos_info = pos_map.get(tkt, {})
        closed = False
        close_err = None
        if act == "CLOSE" and req.auto_execute and tkt in pos_map:
            c_res = bridge.close_position_on_account(tkt, account_id=pos_info.get("account_id"))
            closed = bool(c_res.get("success"))
            if closed:
                get_trade_journal().record_close(
                    ticket=tkt,
                    profit=float(pos_info.get("profit", 0.0)),
                    close_price=c_res.get("closed_price"),
                    close_reason=f"AI Close: {rsn}" if rsn else "AI Close",
                    account_id=pos_info.get("account_id"),
                    login=pos_info.get("login"),
                    symbol=pos_info.get("symbol"),
                )
            else:
                close_err = c_res.get("error")
        enriched.append({
            "ticket": tkt,
            "action": act,
            "reason": rsn,
            "profit": pos_info.get("profit", 0.0),
            "closed": closed,
            "error": close_err,
        })

    return {"model": used_model, "decisions": enriched}


@router.post("/gemini-trade")
async def gemini_analyze_and_trade(req: GeminiTradeRequest) -> Dict[str, Any]:
    """Ask Google Gemini to propose a structured Gold trade, validate via Risk Guard, and optionally execute on MT5 Demo."""
    api_key = _resolve_gemini_api_key(req.api_key)
    if not api_key:
        raise HTTPException(
            status_code=400,
            detail="No GEMINI_API_KEY configured. Add your key in .env or Gemini Chat Settings.",
        )

    bridge = get_mt5_bridge()
    mt5_state = bridge.get_status()

    tick = mt5_state.get("symbol_tick") or {}
    acct = mt5_state.get("account") or {}
    open_positions = mt5_state.get("open_positions") or []
    live_bid = tick.get("bid") or req.current_price or 3550.0
    live_ask = tick.get("ask") or live_bid
    mid_price = round((live_bid + live_ask) / 2.0, 2)

    mode = (req.trading_mode or bridge.risk_config.trading_mode or "standard").lower().strip()
    is_scalp = mode == "scalp"

    # Save Gemini Free-Tier quota: skip API call when max open positions already reached
    if req.auto_execute and mt5_state.get("connected") and len(open_positions) >= bridge.risk_config.max_open_positions:
        return {
            "model": req.model,
            "trading_mode": mode,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "proposal": {
                "action": "HOLD",
                "confidence": 0.0,
                "reference_price": mid_price,
                "stop_loss": 0.0,
                "take_profit": 0.0,
                "suggested_lots": 0.01,
                "reason": f"Skipped Gemini call to save quota: already {len(open_positions)}/{bridge.risk_config.max_open_positions} open positions.",
            },
            "execution": {
                "success": False,
                "skipped": True,
                "reason": f"Max open positions ({bridge.risk_config.max_open_positions}) reached.",
            },
        }

    # For 1-minute scalping, fetch 30 live M1 candles from MT5 broker or real-time 1m spot feed
    candles_to_use = req.recent_candles or []
    if is_scalp:
        mt5_m1 = bridge.get_recent_m1_candles(30)
        if mt5_m1:
            candles_to_use = mt5_m1
        else:
            try:
                from src.api.routers.market import fetch_live_realtime_gold_candles
                live_m1 = fetch_live_realtime_gold_candles(timeframe="M1", limit=30)
                if live_m1:
                    candles_to_use = [
                        {"open": c.open, "high": c.high, "low": c.low, "close": c.close}
                        for c in live_m1
                    ]
            except Exception:
                pass

    m1_stats = _compute_m1_scalp_indicators(candles_to_use) if is_scalp else {}

    # Higher-Timeframe M15 Trend Filter for 1m scalping
    m15_trend_str = "UNKNOWN"
    if is_scalp:
        m15_candles = bridge.get_recent_m15_candles(30)
        if not m15_candles:
            try:
                from src.api.routers.market import fetch_live_realtime_gold_candles
                live_m15 = fetch_live_realtime_gold_candles(timeframe="M15", limit=30)
                if live_m15:
                    m15_candles = [{"open": c.open, "high": c.high, "low": c.low, "close": c.close} for c in live_m15]
            except Exception:
                pass
        if m15_candles:
            m15_stats = _compute_m1_scalp_indicators(m15_candles)
            if m15_stats:
                m15_trend_str = f"{m15_stats['ema_trend']} (M15 EMA9=${m15_stats['ema9']:.2f} vs EMA21=${m15_stats['ema21']:.2f}, RSI7={m15_stats['rsi7']})"

    active_inst = str(mt5_state.get("active_instrument") or "XAUUSD").upper()
    digits = int(tick.get("digits") or (5 if live_bid < 20 else 2))
    # Broker symbols like XAUUSDm have 3 digits, EURUSDm has 5 digits, BTCUSDm has 2 digits
    disp_digits = 5 if active_inst == "EURUSD" else 2
    max_scalp_spread = float(SYMBOL_CONFIGS.get(active_inst, SYMBOL_CONFIGS["XAUUSD"])["max_spread"]["scalp"])

    candles_str = ""
    if candles_to_use:
        rows = []
        for c in candles_to_use[-10:]:
            rows.append(
                f"O={c.get('open', 0):.{disp_digits}f} H={c.get('high', 0):.{disp_digits}f} L={c.get('low', 0):.{disp_digits}f} C={c.get('close', 0):.{disp_digits}f}"
            )
        candles_str = "\n".join(rows)

    m1_stats_str = ""
    if m1_stats:
        m1_stats_str = (
            f"\nCOMPUTED M1 SCALP INDICATORS ({active_inst}):\n"
            f"- Higher-Timeframe M15 Trend Filter: {m15_trend_str}\n"
            f"- M1 EMA 9 / EMA 21: {m1_stats['ema9']:.{disp_digits}f} / {m1_stats['ema21']:.{disp_digits}f} (Trend: {m1_stats['ema_trend']})\n"
            f"- Fast RSI(7): {m1_stats['rsi7']} (Avoid buying >78 or selling <22)\n"
            f"- M1 Volatility ATR(14): {m1_stats['atr14']:.{disp_digits}f}\n"
            f"- 15-Bar Swing High / Low: {m1_stats['swing_high_15']:.{disp_digits}f} / {m1_stats['swing_low_15']:.{disp_digits}f}\n"
            f"- Liquidity Sweep Detector: {m1_stats['sweep_signal']}\n"
        )

    if is_scalp:
        atr_val = float(m1_stats.get("atr14") or (0.0005 if active_inst == "EURUSD" else (50.0 if active_inst == "BTCUSD" else 1.2)))
        if active_inst == "XAUUSD":
            dyn_sl = round(min(3.50, max(1.30, atr_val * 1.5)), 2)
        elif active_inst == "EURUSD":
            dyn_sl = round(min(0.0030, max(0.0006, atr_val * 1.5)), 5)
        else:
            dyn_sl = round(min(400.0, max(40.0, atr_val * 1.5)), 2)
        dyn_tp = round(dyn_sl * 1.6, disp_digits)
        active_training = bool(bridge.risk_config.training_mode)
        chop_rule = (
            "- Active Data-Collection Mode (Train AI): Take valid M1 momentum, EMA pullback, RSI bounce, or liquidity sweep setups in the direction of short-term M1 flow; only return \"HOLD\" if spread ({abs(live_ask - live_bid):.{disp_digits}f}) > {max_scalp_spread:.{disp_digits}f} or price action is completely flat/dead.".format(
                live_ask=live_ask, live_bid=live_bid, disp_digits=disp_digits, max_scalp_spread=max_scalp_spread
            )
            if active_training
            else f"- Anti-Chop Filter: If EMA Trend is CHOPPY/FLAT and Liquidity Sweep is NONE, or spread ({abs(live_ask - live_bid):.{disp_digits}f}) > {max_scalp_spread:.{disp_digits}f}, return \"HOLD\"."
        )
        strategy_rules = f"""MODE: ⚡ INSTITUTIONAL 1-MINUTE (M1) {active_inst} SCALPING PLAYBOOK
Select the highest-probability setup from these 3 institutional M1 strategies:
1. LIQUIDITY SWEEP REVERSAL (ICT Turtle Soup): If Liquidity Sweep Detector shows BULLISH_SWEEP or BEARISH_SWEEP, enter reversal with SL behind the sweep wick.
2. M15-ALIGNED EMA 9/21 PULLBACK: Prefer trades aligned with Higher-Timeframe M15 Trend ({m15_trend_str}). Only take counter-M15-trend trades on strong >=80% Liquidity Sweep Reversals.
3. MOMENTUM DISPLACEMENT BREAKOUT: Strong M1 body close breaking 15-bar high/low with aligned EMA 9/21.

STRICT RULES:
- Return ONLY valid JSON: {{"action": "BUY"|"SELL"|"HOLD", "confidence": float(0.0-1.0), "stop_loss": float, "take_profit": float, "reason": "Name the strategy used + 1 concise sentence"}}.
{chop_rule}
- Dynamic ATR Calibration: Use ~{dyn_sl:.{disp_digits}f} Stop Loss and ~{dyn_tp:.{disp_digits}f} Take Profit (>= 1.5:1 R:R).
- For BUY: stop_loss MUST be strictly below {live_ask:.{disp_digits}f} and take_profit strictly above {live_ask:.{disp_digits}f}.
- For SELL: stop_loss MUST be strictly above {live_bid:.{disp_digits}f} and take_profit strictly below {live_bid:.{disp_digits}f}."""
    else:
        strategy_rules = f"""MODE: 🎯 STANDARD INTRADAY ({active_inst} M5/M15 Structure)
RULES:
1. Return ONLY valid JSON with keys: "action" ("BUY", "SELL", or "HOLD"), "confidence" (float 0.0-1.0), "stop_loss" (float price), "take_profit" (float price), "reason" (concise 1-2 sentence explanation).
2. If setup is unclear or spread/risk is unfavorable, choose "HOLD".
3. For BUY: stop_loss MUST be strictly below {live_ask:.{disp_digits}f} and take_profit strictly above {live_ask:.{disp_digits}f} (at least 1.2x SL distance).
4. For SELL: stop_loss MUST be strictly above {live_bid:.{disp_digits}f} and take_profit strictly below {live_bid:.{disp_digits}f} (at least 1.2x SL distance)."""

    memory_prompt = get_trade_journal().build_ai_memory_prompt(
        instrument=active_inst,
        limit=8,
        include_caution=(not bool(bridge.risk_config.training_mode)),
    )
    memory_block = f"\n{memory_prompt}\n" if memory_prompt else ""

    prompt = f"""You are an institutional {active_inst} quantitative trader connected to an MT5 Demo account.
Analyze the live market data below and return a STRICT JSON trade decision.

LIVE MARKET STATE:
- MT5 Connected: {mt5_state.get('connected')}
- Broker Symbol: {tick.get('symbol', active_inst)}
- Live Bid / Ask: {live_bid:.{disp_digits}f} / {live_ask:.{disp_digits}f} (Spread: {abs(live_ask - live_bid):.{disp_digits}f})
- Account Balance: ${acct.get('balance', 10000.0):.2f} (Mode: {acct.get('trade_mode', 'DEMO')})
- Open Positions Count: {len(mt5_state.get('open_positions') or [])}
- Timeframe: {req.timeframe}
- Market Regime: {req.market_regime or 'Unknown'}
- Quant Model E Bias: {req.model_e_direction or 'WAIT'} ({int((req.model_e_confidence or 0.5) * 100)}% confidence)

RECENT CANDLES (oldest to newest):
{candles_str or 'Not provided'}
{m1_stats_str}{memory_block}
{strategy_rules}
"""

    requested_model = req.model.replace("models/", "").strip()
    fallback_chain = []
    for m_cand in [requested_model, "gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-3-flash-preview", "gemini-3.5-flash"]:
        if m_cand not in fallback_chain:
            fallback_chain.append(m_cand)

    payload = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.2,
            "maxOutputTokens": 2048,
            "responseMimeType": "application/json",
        },
    }

    used_model = requested_model
    proposal: Optional[Dict[str, Any]] = None
    last_err = ""

    async with httpx.AsyncClient(timeout=35.0) as client:
        for cand_model in fallback_chain:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{cand_model}:generateContent?key={api_key}"
            try:
                res = await client.post(url, headers={"Content-Type": "application/json"}, json=payload)
                if res.status_code == 200:
                    data = res.json()
                    raw_text = ""
                    candidates = data.get("candidates", [])
                    if candidates:
                        for p in candidates[0].get("content", {}).get("parts", []):
                            if p.get("thought") is not True and p.get("text"):
                                raw_text += p["text"]
                    proposal = json.loads(raw_text)
                    used_model = cand_model
                    break
                else:
                    last_err = f"{cand_model} ({res.status_code})"
                    logger.warning(f"Gemini model {cand_model} failed ({res.status_code}); trying next fallback...")
            except Exception as exc:
                last_err = f"{cand_model}: {exc}"
                logger.warning(f"Gemini model {cand_model} exception: {exc}")

    # If all Gemini models hit Free-Tier quota (429), fall back to Local Quant M1/Model E Engine
    if proposal is None:
        logger.warning(f"All Gemini models unavailable ({last_err}). Using Local Quant Fallback.")
        used_model = "local-quant-fallback"
        m_dir = (req.model_e_direction or "WAIT").upper()
        m_conf = float(req.model_e_confidence or 0.0)
        # Also check last M1 candle momentum
        if m_dir not in ("BUY", "SELL") and candles_to_use and len(candles_to_use) >= 2:
            last_c = candles_to_use[-1]
            prev_c = candles_to_use[-2]
            delta = float(last_c.get("close", 0)) - float(prev_c.get("open", 0))
            if delta >= 0.8:
                m_dir, m_conf = "BUY", 0.68
            elif delta <= -0.8:
                m_dir, m_conf = "SELL", 0.68

        sl_dist = 2.20 if is_scalp else 5.00
        tp_dist = 3.20 if is_scalp else 7.50
        if m_dir == "BUY":
            proposal = {
                "action": "BUY",
                "confidence": max(m_conf, 0.65),
                "stop_loss": round(live_ask - sl_dist, 2),
                "take_profit": round(live_ask + tp_dist, 2),
                "reason": f"Local Quant M1 Fallback (Gemini quota limit): Bullish momentum ({int(m_conf*100)}%).",
            }
        elif m_dir == "SELL":
            proposal = {
                "action": "SELL",
                "confidence": max(m_conf, 0.65),
                "stop_loss": round(live_bid + sl_dist, 2),
                "take_profit": round(live_bid - tp_dist, 2),
                "reason": f"Local Quant M1 Fallback (Gemini quota limit): Bearish momentum ({int(m_conf*100)}%).",
            }
        else:
            proposal = {
                "action": "HOLD",
                "confidence": 0.0,
                "stop_loss": 0.0,
                "take_profit": 0.0,
                "reason": "Local Quant Fallback (Gemini quota limit): No clear M1 momentum edge.",
            }

    clean_model = used_model

    action = str(proposal.get("action") or "HOLD").upper().strip()
    confidence = float(proposal.get("confidence") or 0.0)
    sl = float(proposal.get("stop_loss") or 0.0)
    tp = float(proposal.get("take_profit") or 0.0)
    reason = str(proposal.get("reason") or "")

    sl_dist = abs(mid_price - sl) if sl > 0 else 5.0
    sizing = (
        bridge.calculate_position_sizing_details(
            stop_loss_distance=sl_dist,
            confidence=confidence,
            direction=action,
        )
        if mt5_state.get("connected")
        else {
            "lot_size": 0.01,
            "balance": float(acct.get("balance") or 0.0),
            "equity": float(acct.get("equity") or 0.0),
            "free_margin": float(acct.get("margin_free") or 0.0),
            "confidence": round(confidence, 2),
            "confidence_multiplier": round(min(1.0, max(0.50, (confidence - 0.55) / 0.30)), 2),
            "effective_risk_pct": bridge.risk_config.max_risk_pct,
            "risk_usd": round(0.01 * sl_dist * 100.0, 2),
            "sl_distance_usd": round(sl_dist, 2),
        }
    )
    suggested_lots = float(sizing["lot_size"])

    execution_result = None
    if req.auto_execute:
        if not mt5_state.get("connected"):
            execution_result = {"success": False, "error": "MT5 not connected. Proposal generated only."}
        elif action not in ("BUY", "SELL"):
            execution_result = {"success": False, "skipped": True, "reason": f"Gemini chose {action}; no order sent."}
        elif confidence < bridge.risk_config.min_confidence:
            execution_result = {
                "success": False,
                "skipped": True,
                "reason": f"Confidence {int(confidence*100)}% < Risk Guard minimum {int(bridge.risk_config.min_confidence*100)}%.",
            }
        else:
            acct_results = bridge.execute_order_all_accounts(
                direction=action,
                stop_loss=sl,
                take_profit=tp,
                confidence=confidence,
                comment=f"Gemini {'Scalp' if is_scalp else 'Std'} {int(confidence*100)}%",
            )
            journal = get_trade_journal()
            m_ctx = {
                "m15_trend": m15_trend_str,
                "ema_trend": m1_stats.get("ema_trend") if m1_stats else None,
                "rsi7": m1_stats.get("rsi7") if m1_stats else None,
                "atr14": m1_stats.get("atr14") if m1_stats else None,
                "sweep_signal": m1_stats.get("sweep_signal") if m1_stats else None,
                "spread": round(abs(live_ask - live_bid), 2),
            }
            for ar in acct_results:
                if ar.get("success") and ar.get("ticket"):
                    journal.record_open(
                        ticket=int(ar["ticket"]),
                        symbol=str(ar.get("symbol") or tick.get("symbol", "XAUUSD")),
                        direction=action,
                        volume=float(ar.get("volume") or suggested_lots),
                        entry_price=float(ar.get("price") or mid_price),
                        sl=float(ar.get("sl") or sl),
                        tp=float(ar.get("tp") or tp),
                        confidence=confidence,
                        model=clean_model,
                        trading_mode=mode,
                        reason=reason,
                        account_id=ar.get("account_id"),
                        account_label=str(ar.get("account_label") or "MT5"),
                        login=ar.get("login"),
                        market_context=m_ctx,
                        instrument=active_inst,
                    )
            first_ok = next((r for r in acct_results if r.get("success")), None)
            if first_ok:
                execution_result = dict(first_ok)
                execution_result["accounts_results"] = acct_results
            else:
                execution_result = dict(acct_results[0]) if acct_results else {"success": False, "error": "No accounts executed."}
                execution_result["accounts_results"] = acct_results

    return {
        "model": clean_model,
        "trading_mode": mode,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "proposal": {
            "action": action,
            "confidence": round(confidence, 2),
            "reference_price": round((live_bid + live_ask) / 2.0, disp_digits),
            "stop_loss": round(sl, disp_digits),
            "take_profit": round(tp, disp_digits),
            "suggested_lots": suggested_lots,
            "sizing": sizing,
            "reason": reason,
        },
        "execution": execution_result,
    }
