"""MetaTrader 5 (MT5) Desktop Bridge with Demo-Account Safety Lock & Risk Guard."""

from __future__ import annotations

import concurrent.futures
import json
import subprocess
import sys
import threading
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.core.config import settings
from src.core.logger import get_logger

logger = get_logger("live.mt5_bridge")

try:
    import MetaTrader5 as mt5
    MT5_PACKAGE_AVAILABLE = True
except ImportError:
    mt5 = None  # type: ignore
    MT5_PACKAGE_AVAILABLE = False


SYMBOL_CONFIGS: Dict[str, Dict[str, Any]] = {
    "XAUUSD": {
        "candidates": ["XAUUSD", "XAUUSDm", "XAUUSD.a", "XAUUSD.raw", "XAUUSD.pro", "XAUUSD.ecn", "XAUUSDc", "GOLD", "GOLDm"],
        "keywords": ("XAUUSD", "GOLD"),
        "max_spread": {"scalp": 0.60, "standard": 1.00},
        "min_sl_dist": 0.20,
    },
    "EURUSD": {
        "candidates": ["EURUSD", "EURUSDm", "EURUSD.a", "EURUSD.raw", "EURUSD.pro", "EURUSD.ecn", "EURUSDc"],
        "keywords": ("EURUSD",),
        "max_spread": {"scalp": 0.00040, "standard": 0.00060},
        "min_sl_dist": 0.00020,
    },
    "BTCUSD": {
        "candidates": ["BTCUSD", "BTCUSDm", "BTCUSD.a", "BTCUSD.raw", "BTCUSD.pro", "BTCUSD.ecn", "BTCUSDc"],
        "keywords": ("BTCUSD",),
        "max_spread": {"scalp": 80.0, "standard": 150.0},
        "min_sl_dist": 10.0,
    },
}
GOLD_SYMBOL_CANDIDATES = SYMBOL_CONFIGS["XAUUSD"]["candidates"]


@dataclass
class RiskGuardConfig:
    demo_only: bool = True
    trading_mode: str = "standard"  # "standard" or "scalp"
    training_mode: bool = False  # True = active data-collection mode
    max_risk_pct: float = 1.0
    max_lot_size: float = 0.10
    max_open_positions: int = 2
    max_spread_usd: float = 0.60  # $0.60 max spread (works for both 2-digit and 3-digit brokers)
    max_spread_points: int = 500
    min_confidence: float = 0.65
    magic_number: int = 20261204


@dataclass
class MT5AccountProfile:
    id: str
    label: str
    login: int
    password: str
    server: str
    terminal_path: Optional[str] = None
    enabled: bool = True
    last_balance: Optional[float] = None
    last_equity: Optional[float] = None
    last_trade_mode: Optional[str] = None
    last_status: Optional[str] = None


class MT5Bridge:
    """Thread-safe wrapper around the official MetaTrader5 Windows IPC library."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._connected: bool = False
        self._active_instrument: str = "XAUUSD"
        self._symbol: Optional[str] = None
        self._last_error: Optional[str] = None
        self.risk_config = RiskGuardConfig()
        self._accounts_file: Path = settings.PAPER_DIR / "mt5_accounts.json"
        self._accounts: List[MT5AccountProfile] = []
        self._load_accounts()

    def _load_accounts(self) -> None:
        if not self._accounts_file.exists():
            return
        try:
            raw = json.loads(self._accounts_file.read_text(encoding="utf-8"))
            self._accounts = [MT5AccountProfile(**item) for item in raw]
        except Exception as e:
            logger.warning(f"Could not load MT5 accounts: {e}")

    def _save_accounts(self) -> None:
        try:
            self._accounts_file.parent.mkdir(parents=True, exist_ok=True)
            self._accounts_file.write_text(
                json.dumps([asdict(a) for a in self._accounts], indent=2),
                encoding="utf-8",
            )
        except Exception as e:
            logger.warning(f"Could not save MT5 accounts: {e}")

    def list_accounts(self) -> List[Dict[str, Any]]:
        """Return saved MT5 account profiles with passwords masked."""
        with self._lock:
            out = []
            for a in self._accounts:
                d = asdict(a)
                d["password"] = "********" if a.password else ""
                out.append(d)
            return out

    def add_account(
        self,
        label: str,
        login: int,
        password: str,
        server: str,
        terminal_path: Optional[str] = None,
        enabled: bool = True,
    ) -> Dict[str, Any]:
        with self._lock:
            acc_id = f"acc-{int(login)}"
            existing = next((a for a in self._accounts if a.id == acc_id), None)
            if existing:
                existing.label = label.strip() or existing.label
                if password:
                    existing.password = password
                existing.server = server.strip()
                existing.terminal_path = terminal_path.strip() if terminal_path else None
                existing.enabled = enabled
            else:
                self._accounts.append(
                    MT5AccountProfile(
                        id=acc_id,
                        label=label.strip() or f"MT5 #{login}",
                        login=int(login),
                        password=password,
                        server=server.strip(),
                        terminal_path=terminal_path.strip() if terminal_path else None,
                        enabled=enabled,
                    )
                )
            self._save_accounts()
            return {"saved": True, "accounts": [
                {**asdict(a), "password": "********" if a.password else ""} for a in self._accounts
            ]}

    def toggle_account(self, account_id: str, enabled: bool) -> Dict[str, Any]:
        with self._lock:
            for a in self._accounts:
                if a.id == account_id:
                    a.enabled = enabled
                    self._save_accounts()
                    return {"updated": True, "id": account_id, "enabled": enabled}
            return {"updated": False, "error": "Account not found"}

    def remove_account(self, account_id: str) -> Dict[str, Any]:
        with self._lock:
            before = len(self._accounts)
            self._accounts = [a for a in self._accounts if a.id != account_id]
            self._save_accounts()
            return {"removed": len(self._accounts) < before, "id": account_id}

    def get_enabled_accounts(self) -> List[MT5AccountProfile]:
        with self._lock:
            return [a for a in self._accounts if a.enabled]

    def _switch_to_account_unlocked(self, acc: MT5AccountProfile) -> Optional[str]:
        """Switch MT5 IPC connection to a specific saved account profile. Returns error string or None."""
        if not MT5_PACKAGE_AVAILABLE:
            return "MetaTrader5 package not installed."
        try:
            mt5.shutdown()
        except Exception:
            pass

        init_kwargs: Dict[str, Any] = {
            "login": int(acc.login),
            "password": acc.password,
            "server": acc.server,
            "timeout": 6000,
        }
        if acc.terminal_path:
            init_kwargs["path"] = acc.terminal_path

        ok = mt5.initialize(**init_kwargs)
        if not ok:
            err = f"Login failed for {acc.label} (#{acc.login}): {mt5.last_error()}"
            acc.last_status = err
            return err

        acct = mt5.account_info()
        if not acct:
            err = f"Account info unavailable for {acc.label} (#{acc.login})"
            acc.last_status = err
            return err

        acc.last_balance = round(float(acct.balance), 2)
        acc.last_equity = round(float(acct.equity), 2)
        acc.last_trade_mode = (
            "DEMO"
            if acct.trade_mode == mt5.ACCOUNT_TRADE_MODE_DEMO
            else ("CONTEST" if acct.trade_mode == mt5.ACCOUNT_TRADE_MODE_CONTEST else "REAL")
        )
        acc.last_status = "OK"
        self._connected = True
        self._symbol = self._detect_gold_symbol()
        return None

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
            if self._connected:
                try:
                    mt5.shutdown()
                except Exception:
                    pass
                self._connected = False

            resolved_path = terminal_path
            if not resolved_path and self._accounts:
                enabled_acc = next((a for a in self._accounts if a.enabled and a.terminal_path), None)
                fallback_acc = enabled_acc or next((a for a in self._accounts if a.terminal_path), None)
                if fallback_acc:
                    resolved_path = fallback_acc.terminal_path

            init_kwargs: Dict[str, Any] = {"timeout": 15000}
            if resolved_path:
                init_kwargs["path"] = resolved_path
            if login:
                init_kwargs["login"] = int(login)
            if password:
                init_kwargs["password"] = password
            if server:
                init_kwargs["server"] = server

            ok = mt5.initialize(**init_kwargs)
            if not ok and "path" in init_kwargs and not terminal_path:
                # Fallback: retry without explicit path in case default MT5 window is open
                retry_kwargs = {k: v for k, v in init_kwargs.items() if k != "path"}
                ok = mt5.initialize(**retry_kwargs)
            if not ok:
                err = mt5.last_error()
                self._connected = False
                if err and err[0] == -6:
                    self._last_error = (
                        f"MT5 Authorization Failed (-6): Wrong Login ID, Trading Password, or exact Server name "
                        f"(e.g. Exness-MT5Trial6 vs Trial7/Trial8). Tip: Leave Login/Password/Server blank to attach to the already-open MT5 window."
                    )
                else:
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

    def set_instrument(self, instrument: str) -> Dict[str, Any]:
        """Switch active trading instrument (XAUUSD, EURUSD, BTCUSD)."""
        inst = instrument.upper().strip()
        if inst not in SYMBOL_CONFIGS:
            return {"success": False, "error": f"Unsupported instrument '{instrument}'. Supported: {list(SYMBOL_CONFIGS.keys())}"}
        with self._lock:
            self._active_instrument = inst
            if self._connected:
                self._symbol = self._detect_symbol(inst)
            return self._build_status_unlocked()

    def _detect_gold_symbol(self) -> Optional[str]:
        return self._detect_symbol(self._active_instrument)

    def _detect_symbol(self, instrument: Optional[str] = None) -> Optional[str]:
        """Find the broker's symbol for the requested instrument and ensure it is visible in Market Watch."""
        if not MT5_PACKAGE_AVAILABLE:
            return None

        inst = (instrument or self._active_instrument or "XAUUSD").upper()
        cfg = SYMBOL_CONFIGS.get(inst, SYMBOL_CONFIGS["XAUUSD"])

        for cand in cfg["candidates"]:
            info = mt5.symbol_info(cand)
            if info is not None:
                mt5.symbol_select(cand, True)
                return cand

        all_syms = mt5.symbols_get() or []
        keywords = cfg["keywords"]
        for s in all_syms:
            name_up = s.name.upper()
            if any(k in name_up for k in keywords):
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
                "active_instrument": self._active_instrument,
                "supported_instruments": list(SYMBOL_CONFIGS.keys()),
                "error": self._last_error,
                "risk_config": {
                    "demo_only": self.risk_config.demo_only,
                    "trading_mode": self.risk_config.trading_mode,
                    "training_mode": self.risk_config.training_mode,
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
            "active_instrument": self._active_instrument,
            "supported_instruments": list(SYMBOL_CONFIGS.keys()),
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
                "training_mode": self.risk_config.training_mode,
                "max_risk_pct": self.risk_config.max_risk_pct,
                "max_lot_size": self.risk_config.max_lot_size,
                "max_open_positions": self.risk_config.max_open_positions,
                "max_spread_points": self.risk_config.max_spread_points,
                "min_confidence": self.risk_config.min_confidence,
            },
        }

    def calculate_safe_lot_size(
        self,
        stop_loss_distance: float,
        confidence: float = 0.75,
        direction: str = "BUY",
    ) -> float:
        """Compute balance-aware, confidence-weighted, margin-checked lot size."""
        details = self.calculate_position_sizing_details(
            stop_loss_distance=stop_loss_distance,
            confidence=confidence,
            direction=direction,
        )
        return float(details["lot_size"])

    def calculate_position_sizing_details(
        self,
        stop_loss_distance: float,
        confidence: float = 0.75,
        direction: str = "BUY",
    ) -> Dict[str, Any]:
        """Calculate dynamic lot size from live balance/equity, confidence, SL distance, and free margin."""
        if not MT5_PACKAGE_AVAILABLE or not self._connected or not self._symbol:
            return {
                "lot_size": 0.01,
                "balance": 0.0,
                "equity": 0.0,
                "free_margin": 0.0,
                "confidence": round(confidence, 2),
                "confidence_multiplier": 1.0,
                "effective_risk_pct": self.risk_config.max_risk_pct,
                "risk_usd": 0.0,
                "sl_distance_usd": round(stop_loss_distance, 2),
            }

        acct = mt5.account_info()
        sym = mt5.symbol_info(self._symbol)
        tick = mt5.symbol_info_tick(self._symbol)
        if not acct or not sym or stop_loss_distance <= 0:
            return {
                "lot_size": 0.01,
                "balance": float(acct.balance) if acct else 0.0,
                "equity": float(acct.equity) if acct else 0.0,
                "free_margin": float(acct.margin_free) if acct else 0.0,
                "confidence": round(confidence, 2),
                "confidence_multiplier": 1.0,
                "effective_risk_pct": self.risk_config.max_risk_pct,
                "risk_usd": 0.0,
                "sl_distance_usd": round(stop_loss_distance, 2),
            }

        # 1. Confidence scaling: 65% -> 0.50x, 75% -> 0.67x, 85%+ -> 1.00x
        conf_scale = round(min(1.0, max(0.50, (confidence - 0.55) / 0.30)), 2)

        # 2. Balance/Equity protection (uses lower of balance or equity during drawdown)
        capital_base = min(float(acct.balance), float(acct.equity))
        effective_risk_pct = round(self.risk_config.max_risk_pct * conf_scale, 2)
        target_risk_usd = round(capital_base * (effective_risk_pct / 100.0), 2)

        contract_size = sym.trade_contract_size or 100.0
        raw_lots = target_risk_usd / (stop_loss_distance * contract_size)

        step = sym.volume_step or 0.01
        clamped = min(raw_lots, self.risk_config.max_lot_size, sym.volume_max)
        clamped = max(clamped, sym.volume_min)
        lots = round(round(clamped / step) * step, 2)
        lots = max(sym.volume_min, min(lots, self.risk_config.max_lot_size))

        # 3. Free Margin Safety Check (never exceed 80% of free margin)
        if tick:
            order_type = mt5.ORDER_TYPE_BUY if direction.upper() == "BUY" else mt5.ORDER_TYPE_SELL
            price = tick.ask if direction.upper() == "BUY" else tick.bid
            max_margin = float(acct.margin_free) * 0.80
            while lots > sym.volume_min:
                req_margin = mt5.order_calc_margin(order_type, self._symbol, lots, price)
                if req_margin is None or req_margin <= max_margin:
                    break
                lots = round(max(sym.volume_min, lots - step), 2)

        actual_risk_usd = round(lots * stop_loss_distance * contract_size, 2)
        actual_risk_pct = round((actual_risk_usd / capital_base) * 100.0, 2) if capital_base > 0 else 0.0

        return {
            "lot_size": lots,
            "balance": round(float(acct.balance), 2),
            "equity": round(float(acct.equity), 2),
            "free_margin": round(float(acct.margin_free), 2),
            "confidence": round(confidence, 2),
            "confidence_multiplier": conf_scale,
            "effective_risk_pct": actual_risk_pct,
            "risk_usd": actual_risk_usd,
            "sl_distance_usd": round(stop_loss_distance, 2),
        }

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

            inst_cfg = SYMBOL_CONFIGS.get(self._active_instrument, SYMBOL_CONFIGS["XAUUSD"])
            spread_usd = round(max(0.0, tick.ask - tick.bid), sym.digits)
            mode_key = "scalp" if self.risk_config.trading_mode == "scalp" else "standard"
            max_allowed_usd = float(inst_cfg["max_spread"][mode_key])
            if spread_usd > max_allowed_usd:
                return {
                    "success": False,
                    "error": f"BLOCKED BY RISK GUARD: {symbol} spread ({spread_usd:.{sym.digits}f}) exceeds max ({max_allowed_usd:.{sym.digits}f}).",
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
            min_sl = float(inst_cfg["min_sl_dist"])
            if stop_loss <= 0 or sl_dist <= min_sl:
                return {"success": False, "error": f"BLOCKED BY RISK GUARD: Valid Stop Loss (dist > {min_sl}) is mandatory."}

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

    def get_recent_m15_candles(self, count: int = 30) -> List[Dict[str, Any]]:
        """Fetch latest 15-minute (M15) candles from MT5 broker for higher-timeframe trend filter."""
        if not MT5_PACKAGE_AVAILABLE:
            return []
        with self._lock:
            if not self._connected:
                return []
            symbol = self._symbol or self._detect_gold_symbol()
            if not symbol:
                return []
            rates = mt5.copy_rates_from_pos(symbol, mt5.TIMEFRAME_M15, 0, count)
            if rates is None or len(rates) == 0:
                return []
            return [
                {
                    "time": int(r["time"]),
                    "open": float(r["open"]),
                    "high": float(r["high"]),
                    "low": float(r["low"]),
                    "close": float(r["close"]),
                    "volume": int(r["tick_volume"]),
                }
                for r in rates
            ]

    def modify_position_sl(self, ticket: int, new_sl: float, account_id: Optional[str] = None) -> Dict[str, Any]:
        """Move Stop Loss (e.g., to Breakeven) on a position."""
        if account_id:
            acc = next((a for a in self.get_enabled_accounts() if a.id == account_id), None)
            if acc and acc.terminal_path:
                return self._run_worker_subprocess({
                    "task": "modify_sl",
                    "ticket": ticket,
                    "sl": new_sl,
                    "account_id": acc.id,
                    "account_label": acc.label,
                    "login": acc.login,
                    "password": acc.password,
                    "server": acc.server,
                    "terminal_path": acc.terminal_path,
                    "risk_config": {"demo_only": self.risk_config.demo_only},
                })
        if not MT5_PACKAGE_AVAILABLE:
            return {"success": False, "error": "MetaTrader5 package not installed."}
        with self._lock:
            if not self._connected:
                return {"success": False, "error": "Not connected to MT5."}
            pos_list = mt5.positions_get(ticket=int(ticket))
            if not pos_list:
                return {"success": False, "error": f"Position #{ticket} not found."}
            pos = pos_list[0]
            sym = mt5.symbol_info(pos.symbol)
            digits = sym.digits if sym else 2
            req = {
                "action": mt5.TRADE_ACTION_SLTP,
                "symbol": pos.symbol,
                "position": pos.ticket,
                "sl": float(round(new_sl, digits)),
                "tp": float(round(pos.tp, digits)),
            }
            res = mt5.order_send(req)
            if res is None or res.retcode != mt5.TRADE_RETCODE_DONE:
                return {"success": False, "error": f"SL modify failed: {res.comment if res else mt5.last_error()}"}
            return {"success": True, "ticket": ticket, "new_sl": round(new_sl, digits)}

    def _run_worker_subprocess(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Run isolated MT5 worker subprocess so multiple terminals execute in parallel."""
        try:
            proc = subprocess.run(
                [sys.executable, "-m", "src.live.mt5_worker"],
                input=json.dumps(payload),
                text=True,
                capture_output=True,
                timeout=20,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                return json.loads(proc.stdout.strip().splitlines()[-1])
            return {
                "account_id": payload.get("account_id"),
                "account_label": payload.get("account_label", "MT5"),
                "login": payload.get("login"),
                "success": False,
                "error": proc.stderr.strip() or "Worker failed",
            }
        except Exception as e:
            return {
                "account_id": payload.get("account_id"),
                "account_label": payload.get("account_label", "MT5"),
                "login": payload.get("login"),
                "success": False,
                "error": str(e),
            }

    def execute_order_all_accounts(
        self,
        direction: str,
        stop_loss: float,
        take_profit: float,
        confidence: float = 0.75,
        comment: str = "Gemini AI",
    ) -> List[Dict[str, Any]]:
        """Execute the same signal simultaneously across the Main Connected Terminal AND all enabled multi-accounts."""
        enabled = self.get_enabled_accounts()
        main_status = self.get_status()
        main_connected = bool(main_status.get("connected"))
        main_acct = main_status.get("account") or {}
        main_login = main_acct.get("login")

        enabled_logins = {a.login for a in enabled}
        include_main = main_connected and (main_login not in enabled_logins)

        results: List[Dict[str, Any]] = []
        risk_dict = {
            "demo_only": self.risk_config.demo_only,
            "trading_mode": self.risk_config.trading_mode,
            "max_risk_pct": self.risk_config.max_risk_pct,
            "max_lot_size": self.risk_config.max_lot_size,
            "max_open_positions": self.risk_config.max_open_positions,
            "max_spread_usd": self.risk_config.max_spread_usd,
            "magic_number": self.risk_config.magic_number,
        }

        # Split enabled accounts into parallel (have terminal_path) vs sequential (no terminal_path)
        parallel_accounts = [a for a in enabled if a.terminal_path]
        sequential_accounts = [a for a in enabled if not a.terminal_path]

        def _exec_main() -> Dict[str, Any]:
            tick = main_status.get("symbol_tick") or {}
            ref = tick.get("ask") if direction.upper() == "BUY" else tick.get("bid")
            sl_dist = abs(float(ref) - stop_loss) if (ref and stop_loss > 0) else 2.5
            lots = self.calculate_safe_lot_size(sl_dist, confidence=confidence, direction=direction)
            res = self.execute_market_order(
                direction=direction,
                stop_loss=stop_loss,
                take_profit=take_profit,
                volume=lots,
                comment=comment,
            )
            res["account_label"] = f"Main (#{main_login})"
            res["login"] = main_login
            return res

        # 1. Execute Main Terminal + all terminal_path accounts IN PARALLEL (same instant!)
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, 1 + len(parallel_accounts))) as pool:
            futures = []
            if include_main:
                futures.append(("main", None, pool.submit(_exec_main)))
            for acc in parallel_accounts:
                payload = {
                    "task": "execute",
                    "account_id": acc.id,
                    "account_label": acc.label,
                    "login": acc.login,
                    "password": acc.password,
                    "server": acc.server,
                    "terminal_path": acc.terminal_path,
                    "instrument": self._active_instrument,
                    "direction": direction,
                    "stop_loss": stop_loss,
                    "take_profit": take_profit,
                    "confidence": confidence,
                    "comment": comment,
                    "risk_config": risk_dict,
                }
                futures.append(("worker", acc, pool.submit(self._run_worker_subprocess, payload)))

            for kind, acc, fut in futures:
                r = fut.result()
                if kind == "worker" and acc is not None:
                    if r.get("balance") is not None:
                        acc.last_balance = r.get("balance")
                    if r.get("trade_mode"):
                        acc.last_trade_mode = r.get("trade_mode")
                    acc.last_status = "OK" if r.get("success") else (r.get("error") or "Error")
                results.append(r)

        # 2. Execute any sequential accounts (without terminal_path)
        for acc in sequential_accounts:
            with self._lock:
                err = self._switch_to_account_unlocked(acc)
            if err:
                results.append({"account_id": acc.id, "account_label": acc.label, "login": acc.login, "success": False, "error": err})
                continue

            status = self.get_status()
            tick = status.get("symbol_tick") or {}
            ref = tick.get("ask") if direction.upper() == "BUY" else tick.get("bid")
            sl_dist = abs(float(ref) - stop_loss) if (ref and stop_loss > 0) else 2.5
            lots = self.calculate_safe_lot_size(sl_dist, confidence=confidence, direction=direction)
            res = self.execute_market_order(
                direction=direction,
                stop_loss=stop_loss,
                take_profit=take_profit,
                volume=lots,
                comment=comment,
            )
            res["account_id"] = acc.id
            res["account_label"] = acc.label
            res["login"] = acc.login
            results.append(res)

        if enabled:
            with self._lock:
                self._save_accounts()
        return results

    def close_position_on_account(self, ticket: int, account_id: Optional[str] = None) -> Dict[str, Any]:
        """Close a ticket, using isolated worker if account has its own terminal_path."""
        if account_id:
            acc = next((a for a in self.get_enabled_accounts() if a.id == account_id), None)
            if acc:
                if acc.terminal_path:
                    return self._run_worker_subprocess({
                        "task": "close",
                        "ticket": ticket,
                        "account_id": acc.id,
                        "account_label": acc.label,
                        "login": acc.login,
                        "password": acc.password,
                        "server": acc.server,
                        "terminal_path": acc.terminal_path,
                        "risk_config": {"demo_only": self.risk_config.demo_only, "magic_number": self.risk_config.magic_number},
                    })
                with self._lock:
                    err = self._switch_to_account_unlocked(acc)
                if err:
                    return {"success": False, "error": err}
        return self.close_position(ticket)

    def get_all_accounts_positions(self, allow_switch: bool = False) -> List[Dict[str, Any]]:
        """Gather open positions across BOTH the Main Connected Terminal and all enabled multi-accounts."""
        all_pos: List[Dict[str, Any]] = []
        seen_tickets = set()

        st = self.get_status()
        if st.get("connected"):
            acct = st.get("account") or {}
            for p in (st.get("open_positions") or []):
                p["account_id"] = None
                p["account_label"] = f"Main (#{acct.get('login')})"
                p["login"] = acct.get("login")
                all_pos.append(p)
                seen_tickets.add(p["ticket"])

        enabled = self.get_enabled_accounts()
        main_login = (st.get("account") or {}).get("login") if st.get("connected") else None
        for acc in enabled:
            if main_login and acc.login == main_login:
                continue
            if acc.terminal_path:
                w_res = self._run_worker_subprocess({
                    "task": "positions",
                    "account_id": acc.id,
                    "account_label": acc.label,
                    "login": acc.login,
                    "password": acc.password,
                    "server": acc.server,
                    "terminal_path": acc.terminal_path,
                    "risk_config": {"demo_only": self.risk_config.demo_only},
                })
                if w_res.get("success"):
                    if w_res.get("balance") is not None:
                        acc.last_balance = w_res.get("balance")
                    if w_res.get("trade_mode"):
                        acc.last_trade_mode = w_res.get("trade_mode")
                    acc.last_status = "OK"
                    for p in (w_res.get("positions") or []):
                        if p["ticket"] not in seen_tickets:
                            all_pos.append(p)
                            seen_tickets.add(p["ticket"])
                continue

            if not allow_switch:
                continue

            with self._lock:
                err = self._switch_to_account_unlocked(acc)
            if err:
                continue
            acc_st = self.get_status()
            for p in (acc_st.get("open_positions") or []):
                if p["ticket"] in seen_tickets:
                    continue
                p["account_id"] = acc.id
                p["account_label"] = acc.label
                p["login"] = acc.login
                all_pos.append(p)
                seen_tickets.add(p["ticket"])
        if enabled:
            with self._lock:
                self._save_accounts()
        return all_pos

    def get_all_accounts_closed_deals(self, hours: int = 24) -> List[Dict[str, Any]]:
        """Fetch recent closed deals across the primary terminal and all enabled terminal_path accounts."""
        all_deals: List[Dict[str, Any]] = []
        seen_deals: set = set()

        st = self.get_status()
        main_login = (st.get("account") or {}).get("login") if st.get("connected") else None
        enabled = self.get_enabled_accounts()

        # Check primary terminal if connected
        if st.get("connected") and self._mt5 is not None:
            try:
                from datetime import timedelta
                with self._lock:
                    to_dt = datetime.now(timezone.utc) + timedelta(hours=1)
                    from_dt = datetime.now(timezone.utc) - timedelta(hours=max(1, hours))
                    raw = self._mt5.history_deals_get(from_dt, to_dt) or []
                    out_entries = {self._mt5.DEAL_ENTRY_OUT, self._mt5.DEAL_ENTRY_OUT_BY}
                    for d in raw:
                        if getattr(d, "entry", -1) not in out_entries:
                            continue
                        if int(d.ticket) in seen_deals:
                            continue
                        net_pnl = float(d.profit) + float(getattr(d, "commission", 0.0)) + float(getattr(d, "swap", 0.0))
                        all_deals.append({
                            "deal_ticket": int(d.ticket),
                            "position_id": int(d.position_id),
                            "symbol": d.symbol,
                            "price": round(float(d.price), 3),
                            "profit": round(float(d.profit), 2),
                            "net_profit": round(net_pnl, 2),
                            "comment": d.comment or "",
                            "closed_at": datetime.fromtimestamp(d.time, tz=timezone.utc).isoformat(),
                            "account_id": None,
                            "login": main_login,
                        })
                        seen_deals.add(int(d.ticket))
            except Exception as exc:
                logger.warning(f"Failed to read primary MT5 closed deals: {exc}")

        for acc in enabled:
            if main_login and acc.login == main_login:
                continue
            if not acc.terminal_path:
                continue
            w_res = self._run_worker_subprocess({
                "task": "deals",
                "hours": hours,
                "account_id": acc.id,
                "account_label": acc.label,
                "login": acc.login,
                "password": acc.password,
                "server": acc.server,
                "terminal_path": acc.terminal_path,
                "risk_config": {"demo_only": self.risk_config.demo_only},
            })
            if w_res.get("success"):
                for d in (w_res.get("deals") or []):
                    dtick = int(d.get("deal_ticket") or 0)
                    if dtick and dtick not in seen_deals:
                        all_deals.append(d)
                        seen_deals.add(dtick)
        return all_deals


_mt5_bridge: Optional[MT5Bridge] = None


def get_mt5_bridge() -> MT5Bridge:
    global _mt5_bridge
    if _mt5_bridge is None:
        _mt5_bridge = MT5Bridge()
    return _mt5_bridge
