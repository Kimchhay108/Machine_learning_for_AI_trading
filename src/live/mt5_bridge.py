"""MetaTrader 5 (MT5) Desktop Bridge with Demo-Account Safety Lock & Risk Guard."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from src.core.logger import get_logger

logger = get_logger("live.mt5_bridge")

try:
    import MetaTrader5 as mt5
    MT5_PACKAGE_AVAILABLE = True
except ImportError:
    mt5 = None  # type: ignore
    MT5_PACKAGE_AVAILABLE = False


GOLD_SYMBOL_CANDIDATES = [
    "XAUUSD",
    "XAUUSDm",
    "XAUUSD.a",
    "XAUUSD.raw",
    "XAUUSD.pro",
    "XAUUSD.ecn",
    "XAUUSDc",
    "GOLD",
    "GOLDm",
]


@dataclass
class RiskGuardConfig:
    demo_only: bool = True
    trading_mode: str = "standard"  # "standard" or "scalp"
    max_risk_pct: float = 1.0
    max_lot_size: float = 0.10
    max_open_positions: int = 2
    max_spread_usd: float = 0.60  # $0.60 max spread (works for both 2-digit and 3-digit brokers)
    max_spread_points: int = 500
    min_confidence: float = 0.65
    magic_number: int = 20261204


class MT5Bridge:
    """Thread-safe wrapper around the official MetaTrader5 Windows IPC library."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._connected: bool = False
        self._symbol: Optional[str] = None
        self._last_error: Optional[str] = None
        self.risk_config = RiskGuardConfig()

    def connect(
        self,
        login: Optional[int] = None,
        password: Optional[str] = None,
        server: Optional[str] = None,
        terminal_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Initialize connection to the local MT5 Desktop terminal."""
        if not MT5_PACKAGE_AVAILABLE:
            return {
                "connected": False,
                "error": "MetaTrader5 Python package is not installed.",
            }

        with self._lock:
            init_kwargs: Dict[str, Any] = {}
            if terminal_path:
                init_kwargs["path"] = terminal_path
            if login:
                init_kwargs["login"] = int(login)
            if password:
                init_kwargs["password"] = password
            if server:
                init_kwargs["server"] = server

            ok = mt5.initialize(**init_kwargs) if init_kwargs else mt5.initialize()
            if not ok:
                err = mt5.last_error()
                self._connected = False
                self._last_error = (
                    f"MT5 initialize failed {err}. Make sure MetaTrader 5 Desktop is installed, "
                    f"open on this Windows PC, and logged into a Demo account."
                )
                logger.warning(self._last_error)
                return {"connected": False, "error": self._last_error}

            self._connected = True
            self._last_error = None
            self._symbol = self._detect_gold_symbol()
            logger.info(f"Connected to MT5 terminal. Detected Gold symbol: {self._symbol}")
            return self._build_status_unlocked()

    def disconnect(self) -> Dict[str, Any]:
        """Shutdown MT5 IPC connection."""
        with self._lock:
            if MT5_PACKAGE_AVAILABLE and self._connected:
                mt5.shutdown()
            self._connected = False
            self._symbol = None
            return {"connected": False, "message": "Disconnected from MT5."}

    def _detect_gold_symbol(self) -> Optional[str]:
        """Find the broker's Gold (XAUUSD) symbol and ensure it is visible in Market Watch."""
        if not MT5_PACKAGE_AVAILABLE:
            return None

        for cand in GOLD_SYMBOL_CANDIDATES:
            info = mt5.symbol_info(cand)
            if info is not None:
                mt5.symbol_select(cand, True)
                return cand

        # Fallback: scan all symbols containing XAUUSD or GOLD
        all_syms = mt5.symbols_get() or []
        for s in all_syms:
            name_up = s.name.upper()
            if "XAUUSD" in name_up or name_up == "GOLD":
                mt5.symbol_select(s.name, True)
                return s.name
        return None

    def get_status(self) -> Dict[str, Any]:
        """Return live MT5 connection state, account info, symbol tick, and open positions."""
        with self._lock:
            return self._build_status_unlocked()

    def _build_status_unlocked(self) -> Dict[str, Any]:
        if not MT5_PACKAGE_AVAILABLE:
            return {
                "package_installed": False,
                "connected": False,
                "error": "MetaTrader5 package not installed.",
            }

        if not self._connected:
            return {
                "package_installed": True,
                "connected": False,
                "error": self._last_error,
                "risk_config": {
                    "demo_only": self.risk_config.demo_only,
                    "trading_mode": self.risk_config.trading_mode,
                    "max_risk_pct": self.risk_config.max_risk_pct,
                    "max_lot_size": self.risk_config.max_lot_size,
                    "max_open_positions": self.risk_config.max_open_positions,
                    "max_spread_points": self.risk_config.max_spread_points,
                    "min_confidence": self.risk_config.min_confidence,
                },
            }

        acct = mt5.account_info()
        term = mt5.terminal_info()
        if acct is None or term is None:
            self._connected = False
            return {
                "package_installed": True,
                "connected": False,
                "error": "Lost connection to MT5 terminal. Please reconnect.",
            }

        is_demo = acct.trade_mode == mt5.ACCOUNT_TRADE_MODE_DEMO
        trade_mode_label = (
            "DEMO"
            if acct.trade_mode == mt5.ACCOUNT_TRADE_MODE_DEMO
            else ("CONTEST" if acct.trade_mode == mt5.ACCOUNT_TRADE_MODE_CONTEST else "REAL")
        )

        if not self._symbol:
            self._symbol = self._detect_gold_symbol()

        tick_data = None
        if self._symbol:
            tick = mt5.symbol_info_tick(self._symbol)
            sym_info = mt5.symbol_info(self._symbol)
            if tick and sym_info:
                spread_usd = round(max(0.0, tick.ask - tick.bid), sym_info.digits)
                tick_data = {
                    "symbol": self._symbol,
                    "bid": round(tick.bid, sym_info.digits),
                    "ask": round(tick.ask, sym_info.digits),
                    "spread_points": sym_info.spread,
                    "spread_usd": spread_usd,
                    "digits": sym_info.digits,
                    "volume_min": sym_info.volume_min,
                    "volume_max": sym_info.volume_max,
                    "volume_step": sym_info.volume_step,
                }

        positions_raw = mt5.positions_get() or []
        positions: List[Dict[str, Any]] = []
        for pos in positions_raw:
            positions.append({
                "ticket": pos.ticket,
                "symbol": pos.symbol,
                "type": "BUY" if pos.type == mt5.ORDER_TYPE_BUY else "SELL",
                "volume": pos.volume,
                "price_open": pos.price_open,
                "price_current": pos.price_current,
                "sl": pos.sl,
                "tp": pos.tp,
                "profit": round(pos.profit, 2),
                "magic": pos.magic,
                "comment": pos.comment,
                "time": datetime.fromtimestamp(pos.time, tz=timezone.utc).isoformat(),
            })

        return {
            "package_installed": True,
            "connected": True,
            "algo_trading_enabled": bool(term.trade_allowed),
            "account": {
                "login": acct.login,
                "name": acct.name,
                "server": acct.server,
                "currency": acct.currency,
                "balance": round(acct.balance, 2),
                "equity": round(acct.equity, 2),
                "profit": round(acct.profit, 2),
                "margin_free": round(acct.margin_free, 2),
                "leverage": acct.leverage,
                "trade_mode": trade_mode_label,
                "is_demo": is_demo,
            },
            "symbol_tick": tick_data,
            "open_positions": positions,
            "risk_config": {
                "demo_only": self.risk_config.demo_only,
                "trading_mode": self.risk_config.trading_mode,
                "max_risk_pct": self.risk_config.max_risk_pct,
                "max_lot_size": self.risk_config.max_lot_size,
                "max_open_positions": self.risk_config.max_open_positions,
                "max_spread_points": self.risk_config.max_spread_points,
                "min_confidence": self.risk_config.min_confidence,
            },
        }

    def calculate_safe_lot_size(self, stop_loss_distance: float) -> float:
        """Compute risk-guarded lot size from account balance and SL distance."""
        if not MT5_PACKAGE_AVAILABLE or not self._connected or not self._symbol:
            return 0.01

        acct = mt5.account_info()
        sym = mt5.symbol_info(self._symbol)
        if not acct or not sym or stop_loss_distance <= 0:
            return 0.01

        risk_usd = acct.balance * (self.risk_config.max_risk_pct / 100.0)
        # For XAUUSD, 1.00 lot = 100 oz -> $100 per $1.00 move
        contract_size = sym.trade_contract_size or 100.0
        raw_lots = risk_usd / (stop_loss_distance * contract_size)
        clamped = min(raw_lots, self.risk_config.max_lot_size, sym.volume_max)
        clamped = max(clamped, sym.volume_min)

        step = sym.volume_step or 0.01
        rounded = round(round(clamped / step) * step, 2)
        return max(sym.volume_min, min(rounded, self.risk_config.max_lot_size))

    def execute_market_order(
        self,
        direction: str,
        stop_loss: float,
        take_profit: float,
        volume: Optional[float] = None,
        comment: str = "Gemini AI Demo",
    ) -> Dict[str, Any]:
        """Execute a BUY or SELL market order on MT5 with full Risk Guard checks."""
        if not MT5_PACKAGE_AVAILABLE:
            return {"success": False, "error": "MetaTrader5 package not installed."}

        with self._lock:
            if not self._connected:
                return {"success": False, "error": "Not connected to MT5 terminal."}

            acct = mt5.account_info()
            term = mt5.terminal_info()
            if not acct or not term:
                return {"success": False, "error": "MT5 account/terminal unavailable."}

            if self.risk_config.demo_only and acct.trade_mode != mt5.ACCOUNT_TRADE_MODE_DEMO:
                return {
                    "success": False,
                    "error": "BLOCKED BY SAFETY LOCK: Connected account is NOT a Demo account.",
                }

            if not term.trade_allowed:
                return {
                    "success": False,
                    "error": "Algo Trading is disabled in MT5. Click the green 'Algo Trading' button in MT5 toolbar.",
                }

            symbol = self._symbol or self._detect_gold_symbol()
            if not symbol:
                return {"success": False, "error": "Could not find Gold (XAUUSD) symbol in MT5."}

            sym = mt5.symbol_info(symbol)
            tick = mt5.symbol_info_tick(symbol)
            if not sym or not tick:
                return {"success": False, "error": f"No live tick for {symbol}."}

            spread_usd = round(max(0.0, tick.ask - tick.bid), sym.digits)
            max_allowed_usd = 0.60 if self.risk_config.trading_mode == "scalp" else 1.00
            if spread_usd > max_allowed_usd:
                return {
                    "success": False,
                    "error": f"BLOCKED BY RISK GUARD: Spread (${spread_usd:.2f}) exceeds max (${max_allowed_usd:.2f}).",
                }

            open_pos = mt5.positions_get(symbol=symbol) or []
            if len(open_pos) >= self.risk_config.max_open_positions:
                return {
                    "success": False,
                    "error": f"BLOCKED BY RISK GUARD: Already {len(open_pos)} open positions (max {self.risk_config.max_open_positions}).",
                }

            dir_up = direction.upper().strip()
            if dir_up not in ("BUY", "SELL"):
                return {"success": False, "error": f"Invalid direction '{direction}'."}

            price = tick.ask if dir_up == "BUY" else tick.bid
            sl_dist = abs(price - stop_loss)
            if stop_loss <= 0 or sl_dist <= 0.2:
                return {"success": False, "error": "BLOCKED BY RISK GUARD: Valid Stop Loss is mandatory."}

            if dir_up == "BUY" and not (stop_loss < price < take_profit):
                return {"success": False, "error": "Invalid BUY levels: must satisfy SL < Price < TP."}
            if dir_up == "SELL" and not (take_profit < price < stop_loss):
                return {"success": False, "error": "Invalid SELL levels: must satisfy TP < Price < SL."}

            lots = volume if (volume and volume > 0) else self.calculate_safe_lot_size(sl_dist)
            lots = min(lots, self.risk_config.max_lot_size)

            order_type = mt5.ORDER_TYPE_BUY if dir_up == "BUY" else mt5.ORDER_TYPE_SELL
            request = {
                "action": mt5.TRADE_ACTION_DEAL,
                "symbol": symbol,
                "volume": float(lots),
                "type": order_type,
                "price": float(round(price, sym.digits)),
                "sl": float(round(stop_loss, sym.digits)),
                "tp": float(round(take_profit, sym.digits)),
                "deviation": 20,
                "magic": self.risk_config.magic_number,
                "comment": comment[:31],
                "type_time": mt5.ORDER_TIME_GTC,
                "type_filling": mt5.ORDER_FILLING_IOC,
            }

            result = mt5.order_send(request)
            if result is None:
                return {"success": False, "error": f"order_send returned None: {mt5.last_error()}"}

            if result.retcode != mt5.TRADE_RETCODE_DONE:
                # Retry with FOK if IOC unsupported by broker
                request["type_filling"] = mt5.ORDER_FILLING_FOK
                result = mt5.order_send(request)

            if result is None or result.retcode != mt5.TRADE_RETCODE_DONE:
                err_code = result.retcode if result else mt5.last_error()
                err_comment = result.comment if result else "Unknown error"
                return {
                    "success": False,
                    "error": f"MT5 order rejected (code {err_code}): {err_comment}",
                }

            logger.info(
                f"MT5 DEMO ORDER EXECUTED: {dir_up} {lots} {symbol} @ {result.price} | SL={stop_loss} | TP={take_profit} | Ticket={result.order}"
            )
            return {
                "success": True,
                "ticket": result.order,
                "symbol": symbol,
                "direction": dir_up,
                "volume": lots,
                "price": result.price,
                "sl": round(stop_loss, sym.digits),
                "tp": round(take_profit, sym.digits),
                "comment": comment,
            }

    def close_position(self, ticket: int) -> Dict[str, Any]:
        """Close an open MT5 position by ticket ID."""
        if not MT5_PACKAGE_AVAILABLE:
            return {"success": False, "error": "MetaTrader5 package not installed."}

        with self._lock:
            if not self._connected:
                return {"success": False, "error": "Not connected to MT5."}

            pos_list = mt5.positions_get(ticket=int(ticket))
            if not pos_list:
                return {"success": False, "error": f"Position ticket {ticket} not found."}

            pos = pos_list[0]
            tick = mt5.symbol_info_tick(pos.symbol)
            if not tick:
                return {"success": False, "error": f"No live tick for {pos.symbol}."}

            close_type = mt5.ORDER_TYPE_SELL if pos.type == mt5.ORDER_TYPE_BUY else mt5.ORDER_TYPE_BUY
            close_price = tick.bid if pos.type == mt5.ORDER_TYPE_BUY else tick.ask

            request = {
                "action": mt5.TRADE_ACTION_DEAL,
                "symbol": pos.symbol,
                "volume": pos.volume,
                "type": close_type,
                "position": pos.ticket,
                "price": close_price,
                "deviation": 20,
                "magic": self.risk_config.magic_number,
                "comment": "Close via Gemini UI",
                "type_time": mt5.ORDER_TIME_GTC,
                "type_filling": mt5.ORDER_FILLING_IOC,
            }

            result = mt5.order_send(request)
            if result is None or result.retcode != mt5.TRADE_RETCODE_DONE:
                request["type_filling"] = mt5.ORDER_FILLING_FOK
                result = mt5.order_send(request)

            if result is None or result.retcode != mt5.TRADE_RETCODE_DONE:
                return {
                    "success": False,
                    "error": f"Failed to close ticket {ticket}: {result.comment if result else mt5.last_error()}",
                }

            return {"success": True, "ticket": ticket, "closed_price": result.price}

    def get_recent_m1_candles(self, count: int = 15) -> List[Dict[str, Any]]:
        """Fetch latest 1-minute (M1) candles directly from the connected MT5 broker."""
        if not MT5_PACKAGE_AVAILABLE:
            return []
        with self._lock:
            if not self._connected:
                return []
            symbol = self._symbol or self._detect_gold_symbol()
            if not symbol:
                return []
            rates = mt5.copy_rates_from_pos(symbol, mt5.TIMEFRAME_M1, 0, count)
            if rates is None or len(rates) == 0:
                return []
            out: List[Dict[str, Any]] = []
            for r in rates:
                out.append({
                    "time": int(r["time"]),
                    "open": float(r["open"]),
                    "high": float(r["high"]),
                    "low": float(r["low"]),
                    "close": float(r["close"]),
                    "volume": int(r["tick_volume"]),
                })
            return out


_mt5_bridge: Optional[MT5Bridge] = None


def get_mt5_bridge() -> MT5Bridge:
    global _mt5_bridge
    if _mt5_bridge is None:
        _mt5_bridge = MT5Bridge()
    return _mt5_bridge
