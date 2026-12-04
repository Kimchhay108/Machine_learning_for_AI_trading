"""MetaTrader 5 (MT5) Demo Bridge & Gemini AI Trade Execution Router."""

import json
import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
import httpx
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from src.api.routers.chat import _resolve_gemini_api_key
from src.core.logger import get_logger
from src.live.mt5_bridge import get_mt5_bridge

logger = get_logger("api.mt5")
router = APIRouter(prefix="/api/mt5", tags=["MT5 Demo Bridge"])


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
    max_risk_pct: float = Field(default=1.0, ge=0.1, le=5.0)
    max_lot_size: float = Field(default=0.10, ge=0.01, le=1.0)
    max_open_positions: int = Field(default=2, ge=1, le=5)
    max_spread_points: int = Field(default=500, ge=5, le=2000)
    min_confidence: float = Field(default=0.65, ge=0.50, le=0.95)


class MT5OrderRequest(BaseModel):
    direction: str = Field(..., description="'BUY' or 'SELL'")
    stop_loss: float
    take_profit: float
    volume: Optional[float] = None
    comment: str = "Gemini AI Demo"


class GeminiTradeRequest(BaseModel):
    model: str = "gemini-3.5-flash"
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
    """Get MT5 connection status, account metrics, symbol tick, and open positions."""
    return get_mt5_bridge().get_status()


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
def close_mt5_position(ticket: int) -> Dict[str, Any]:
    """Close an open MT5 position by ticket."""
    return get_mt5_bridge().close_position(ticket)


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
    live_bid = tick.get("bid") or req.current_price or 3550.0
    live_ask = tick.get("ask") or live_bid
    mid_price = round((live_bid + live_ask) / 2.0, 2)

    mode = (req.trading_mode or bridge.risk_config.trading_mode or "standard").lower().strip()
    is_scalp = mode == "scalp"

    # For 1-minute scalping, prefer live M1 candles from MT5 broker or real-time 1m spot feed
    candles_to_use = req.recent_candles or []
    if is_scalp:
        mt5_m1 = bridge.get_recent_m1_candles(12)
        if mt5_m1:
            candles_to_use = mt5_m1
        else:
            try:
                from src.api.routers.market import fetch_live_realtime_gold_candles
                live_m1 = fetch_live_realtime_gold_candles(timeframe="M1", limit=12)
                if live_m1:
                    candles_to_use = [
                        {"open": c.open, "high": c.high, "low": c.low, "close": c.close}
                        for c in live_m1
                    ]
            except Exception:
                pass

    candles_str = ""
    if candles_to_use:
        rows = []
        for c in candles_to_use[-10:]:
            rows.append(
                f"O={c.get('open', 0):.2f} H={c.get('high', 0):.2f} L={c.get('low', 0):.2f} C={c.get('close', 0):.2f}"
            )
        candles_str = "\n".join(rows)

    if is_scalp:
        strategy_rules = f"""MODE: ⚡ 1-MINUTE (M1) FAST SCALPING
RULES:
1. Return ONLY valid JSON with keys: "action" ("BUY", "SELL", or "HOLD"), "confidence" (float 0.0-1.0), "stop_loss" (float price), "take_profit" (float price), "reason" (concise 1-2 sentence explanation).
2. Analyze the 1-minute (M1) candles above for micro-momentum bursts, 1m liquidity sweeps, or immediate trend continuation.
3. Use TIGHT 1m Scalping Stop Loss ($1.50 to $3.00 from live price) and QUICK Take Profit (1.2x to 1.5x SL distance, e.g., $2.00 to $4.50).
4. Current spread is ${abs(live_ask - live_bid):.2f}. Only choose "HOLD" if spread > $0.60 or 1m candles are completely flat with zero directional edge.
5. For BUY: stop_loss MUST be strictly below {live_ask:.2f} and take_profit strictly above {live_ask:.2f}.
6. For SELL: stop_loss MUST be strictly above {live_bid:.2f} and take_profit strictly below {live_bid:.2f}."""
    else:
        strategy_rules = f"""MODE: 🎯 STANDARD INTRADAY (M5/M15 Structure)
RULES:
1. Return ONLY valid JSON with keys: "action" ("BUY", "SELL", or "HOLD"), "confidence" (float 0.0-1.0), "stop_loss" (float price), "take_profit" (float price), "reason" (concise 1-2 sentence explanation).
2. If setup is unclear or spread/risk is unfavorable, choose "HOLD".
3. For BUY: stop_loss MUST be strictly below {live_ask:.2f} (e.g. $4-$10 below) and take_profit strictly above {live_ask:.2f} (at least 1.2x SL distance).
4. For SELL: stop_loss MUST be strictly above {live_bid:.2f} (e.g. $4-$10 above) and take_profit strictly below {live_bid:.2f} (at least 1.2x SL distance)."""

    prompt = f"""You are an institutional Gold (XAUUSD) quantitative trader connected to an MT5 Demo account.
Analyze the live market data below and return a STRICT JSON trade decision.

LIVE MARKET STATE:
- MT5 Connected: {mt5_state.get('connected')}
- Broker Symbol: {tick.get('symbol', 'XAUUSD')}
- Live Bid / Ask: ${live_bid:.2f} / ${live_ask:.2f} (Spread: ${abs(live_ask - live_bid):.2f})
- Account Balance: ${acct.get('balance', 10000.0):.2f} (Mode: {acct.get('trade_mode', 'DEMO')})
- Open Positions Count: {len(mt5_state.get('open_positions') or [])}
- Timeframe: {req.timeframe}
- Market Regime: {req.market_regime or 'Unknown'}
- Quant Model E Bias: {req.model_e_direction or 'WAIT'} ({int((req.model_e_confidence or 0.5) * 100)}% confidence)

RECENT CANDLES (oldest to newest):
{candles_str or 'Not provided'}

{strategy_rules}
"""

    clean_model = req.model.replace("models/", "").strip()
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{clean_model}:generateContent?key={api_key}"
    payload = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.2,
            "maxOutputTokens": 2048,
            "responseMimeType": "application/json",
        },
    }

    async with httpx.AsyncClient(timeout=45.0) as client:
        res = await client.post(url, headers={"Content-Type": "application/json"}, json=payload)

    if res.status_code != 200:
        raise HTTPException(status_code=res.status_code, detail=f"Gemini API Error: {res.text}")

    data = res.json()
    raw_text = ""
    candidates = data.get("candidates", [])
    if candidates:
        for p in candidates[0].get("content", {}).get("parts", []):
            if p.get("thought") is not True and p.get("text"):
                raw_text += p["text"]

    try:
        proposal = json.loads(raw_text)
    except Exception:
        raise HTTPException(status_code=500, detail=f"Gemini returned non-JSON output: {raw_text[:200]}")

    action = str(proposal.get("action") or "HOLD").upper().strip()
    confidence = float(proposal.get("confidence") or 0.0)
    sl = float(proposal.get("stop_loss") or 0.0)
    tp = float(proposal.get("take_profit") or 0.0)
    reason = str(proposal.get("reason") or "")

    sl_dist = abs(mid_price - sl) if sl > 0 else 5.0
    suggested_lots = bridge.calculate_safe_lot_size(sl_dist) if mt5_state.get("connected") else 0.01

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
            execution_result = bridge.execute_market_order(
                direction=action,
                stop_loss=sl,
                take_profit=tp,
                volume=suggested_lots,
                comment=f"Gemini {'Scalp' if is_scalp else 'Std'} {int(confidence*100)}%",
            )

    return {
        "model": clean_model,
        "trading_mode": mode,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "proposal": {
            "action": action,
            "confidence": round(confidence, 2),
            "reference_price": mid_price,
            "stop_loss": round(sl, 2),
            "take_profit": round(tp, 2),
            "suggested_lots": suggested_lots,
            "reason": reason,
        },
        "execution": execution_result,
    }
